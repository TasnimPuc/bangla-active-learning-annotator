"""Active learning with modAL: query strategies, the simulated annotation loop used for the benchmark, and the
interactive session used by the Streamlit annotation tool."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def _patch_modal():
    """modAL 0.4.2 calls check_X_y(force_all_finite=...): renamed ensure_all_finite in scikit-learn 1.6 (deprecated,
    one FutureWarning per call) and removed in 1.8. Always pass the new name when it exists."""
    import sklearn.utils as su
    import modAL.models.learners as L
    if "ensure_all_finite" not in inspect.signature(su.check_X_y).parameters or getattr(L.check_X_y, "_patched", False):
        return

    def check_X_y(*a, force_all_finite=True, **k):
        return su.check_X_y(*a, ensure_all_finite=force_all_finite, **k)
    check_X_y._patched = True
    L.check_X_y = check_X_y


def estimator(C=2.0, seed=0):
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=seed)


def strategy(name):
    from modAL.batch import uncertainty_batch_sampling
    from modAL.uncertainty import entropy_sampling, margin_sampling, uncertainty_sampling

    def random_sampling(clf, X, n_instances=1, rng=None):
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(len(X), size=min(n_instances, len(X)), replace=False)
        return idx, X[idx]
    return {"random": random_sampling, "least_confidence": uncertainty_sampling, "margin": margin_sampling,
            "entropy": entropy_sampling, "ranked_batch": uncertainty_batch_sampling}[name]


def stratified_start(y, n, rng):
    classes = np.unique(y)
    per = max(1, n // len(classes))
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), min(per, int((y == c).sum())), replace=False) for c in classes])
    rest = np.setdiff1d(np.arange(len(y)), idx)
    if len(idx) < n:
        idx = np.concatenate([idx, rng.choice(rest, n - len(idx), replace=False)])
    return idx


def simulate(X, y, Xt, yt, name, seed, init, batch, budget, C) -> dict:
    """One annotation run: the oracle answers with the true label. -> {'n': [...], 'f1': [...], 'order': [...]}"""
    _patch_modal()
    from modAL.models import ActiveLearner
    rng = np.random.default_rng(seed)
    start = stratified_start(y, init, rng)
    pool = np.setdiff1d(np.arange(len(y)), start)
    q = strategy(name)
    if name == "random":
        qs = lambda clf, Xp, n_instances=1: q(clf, Xp, n_instances, rng)
    else:
        qs = q
    learner = ActiveLearner(estimator=estimator(C, seed), query_strategy=qs, X_training=X[start], y_training=y[start])
    order, ns, f1s = [int(i) for i in start], [], []

    def score():
        ns.append(len(order))
        f1s.append(float(f1_score(yt, learner.predict(Xt), average="macro")))
    score()
    while len(order) < budget and len(pool):
        k = min(batch, budget - len(order), len(pool))
        idx, _ = learner.query(X[pool], n_instances=k)
        idx = np.asarray(idx).ravel()[:k]
        chosen = pool[idx]
        learner.teach(X[chosen], y[chosen])
        order += [int(i) for i in chosen]
        pool = np.delete(pool, idx)
        score()
    return {"n": ns, "f1": f1s, "order": order}


def full_data_f1(X, y, Xt, yt, C, seed=0) -> float:
    return float(f1_score(yt, estimator(C, seed).fit(X, y).predict(Xt), average="macro"))


def labels_to_reach(n, f1, target):
    for a, b in zip(n, f1):
        if b >= target:
            return int(a)
    return None


def aulc(n, f1):
    """Area under the learning curve, normalised by the label range."""
    n, f1 = np.asarray(n, float), np.asarray(f1, float)
    return float(np.trapezoid(f1, n) / (n[-1] - n[0])) if len(n) > 1 else float(f1[0])


# ------------------------------------------------------------------ interactive annotation session
class Session:
    """State of one annotation project: texts, their embeddings, the labels given so far (persisted to JSON)."""

    def __init__(self, texts, X, labels, path=None, strategy_name="margin", C=2.0, seed=0):
        _patch_modal()
        self.texts, self.X, self.labels = list(texts), np.asarray(X), list(labels)
        self.path = Path(path) if path else None
        self.strategy_name, self.C, self.seed = strategy_name, C, seed
        self.given: dict[int, int] = {}
        self.skipped: set[int] = set()
        if self.path and self.path.exists():
            j = json.loads(self.path.read_text(encoding="utf-8"))
            if j.get("n") == len(self.texts) and j.get("labels") == self.labels:
                self.given = {int(k): v for k, v in j["given"].items()}
                self.skipped = set(j.get("skipped", []))
        self.clf = None
        self._fit()

    def _fit(self):
        from modAL.models import ActiveLearner
        if len(set(self.given.values())) >= 2:
            idx = list(self.given)
            q = strategy(self.strategy_name)
            rng = np.random.default_rng(self.seed + len(idx))
            qs = (lambda clf, Xp, n_instances=1: q(clf, Xp, n_instances, rng)) if self.strategy_name == "random" else q
            self.learner = ActiveLearner(estimator=estimator(self.C, self.seed), query_strategy=qs,
                                         X_training=self.X[idx], y_training=np.array([self.given[i] for i in idx]))
            self.clf = self.learner.estimator
        else:
            self.learner = self.clf = None

    def save(self):
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(dict(n=len(self.texts), labels=self.labels, given=self.given, skipped=sorted(self.skipped)),
                                            ensure_ascii=False), encoding="utf-8")

    def pool(self):
        return np.array([i for i in range(len(self.texts)) if i not in self.given and i not in self.skipped])

    def next_batch(self, k=5):
        """Most informative unlabeled items (random until every label has been used once)."""
        pool = self.pool()
        if not len(pool):
            return []
        if self.clf is None or len(set(self.given.values())) < len(self.labels):
            rng = np.random.default_rng(self.seed + len(self.given))
            return [int(i) for i in rng.choice(pool, min(k, len(pool)), replace=False)]
        idx, _ = self.learner.query(self.X[pool], n_instances=min(k, len(pool)))
        return [int(pool[i]) for i in np.asarray(idx).ravel()][:k]

    def predict(self, i):
        if self.clf is None:
            return None, None
        p = self.clf.predict_proba(self.X[[i]])[0]
        j = int(np.argmax(p))
        return int(self.clf.classes_[j]), float(p[j])

    def label(self, i, lab):
        self.given[int(i)] = int(lab)
        self.skipped.discard(int(i))
        self._fit()
        self.save()

    def skip(self, i):
        self.skipped.add(int(i))
        self.save()

    def auto_label(self, threshold=0.95):
        """Model labels for unlabeled items it is very sure about (returned, not stored)."""
        if self.clf is None:
            return {}
        pool = self.pool()
        if not len(pool):
            return {}
        P = self.clf.predict_proba(self.X[pool])
        keep = P.max(1) >= threshold
        return {int(i): int(self.clf.classes_[j]) for i, j, k in zip(pool, P.argmax(1), keep) if k}

    def export(self, include_auto=False, threshold=0.95):
        import pandas as pd
        rows = [dict(text=self.texts[i], label=self.labels[l], source="human") for i, l in self.given.items()]
        if include_auto:
            rows += [dict(text=self.texts[i], label=self.labels[l], source="model") for i, l in self.auto_label(threshold).items()]
        return pd.DataFrame(rows)
