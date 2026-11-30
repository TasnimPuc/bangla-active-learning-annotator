"""SentNoB -> sentence embeddings (cached) -> simulated annotation with modAL query strategies vs random sampling
(several seeds, finished runs cached) -> learning curves, labels saved -> classifier .pth + report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import al, data, embed, report
from .config import Config

log = logging.getLogger("annotator")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def run(cfg: Config, encoder_factory=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables", "runs"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)

    # %% SentNoB | Noisy Bangla comments with the official train / test split; the training split is the unlabelled pool the annotator works through.
    # show: data_tab
    d = data.load(cfg, out)
    data_tab = data.summary(d, cfg.labels)
    tr, te = d["train"], d["test"]
    y, yt = tr.label.values, te.label.values

    # %% Embeddings | Every comment encoded once with multilingual-e5 (cached in the bucket); the classifier is a logistic regression on top, retrained in milliseconds after each round.
    # show: pd.DataFrame({"set": ["pool", "test"], "shape": [str(X.shape), str(Xt.shape)]})
    enc = encoder_factory() if encoder_factory else embed.Encoder(cfg.embedder, cfg.embed_batch)
    X = embed.embed(enc, list(tr.text), out, store, "train")
    Xt = embed.embed(enc, list(te.text), out, store, "test")
    full = al.full_data_f1(X, y, Xt, yt, cfg.C, cfg.seed)

    # %% Simulated annotation | Each strategy picks the next comments to label; the oracle answers with the gold label. Finished (strategy, seed) runs are cached in the bucket.
    # show: res
    runs = {}
    for name in cfg.strategies:
        runs[name] = []
        for sd in range(cfg.seeds):
            key = f"{name}_s{cfg.seed + sd}_{cfg.init_labels}_{cfg.batch}_{cfg.budget}_{cfg.C}_{enc.name.replace('/', '_')}_{len(y)}.json"
            f = out / "runs" / key
            if not f.exists() and store is not None:
                store.get(f"runs/{key}", f)
            if f.exists():
                r = json.loads(f.read_text())
            else:
                r = al.simulate(X, y, Xt, yt, name, cfg.seed + sd, cfg.init_labels, cfg.batch, cfg.budget, cfg.C)
                f.write_text(json.dumps(r))
                if store is not None:
                    store.put(f, f"runs/{key}")
            runs[name].append(r)
        log.info("%s: final macro-F1 %.4f (mean of %d seeds)", name, np.mean([r["f1"][-1] for r in runs[name]]), cfg.seeds)
    rows = []
    for name, rs in runs.items():
        row = dict(strategy=name, aulc=np.mean([al.aulc(r["n"], r["f1"]) for r in rs]),
                   aulc_std=np.std([al.aulc(r["n"], r["f1"]) for r in rs]))
        for k in (100, 200, 500, cfg.budget):
            vals = [r["f1"][r["n"].index(k)] for r in rs if k in r["n"]]
            if vals:
                row[f"f1@{k}"] = float(np.mean(vals))
        for tg in cfg.targets:
            need = [al.labels_to_reach(r["n"], r["f1"], tg * full) for r in rs]
            got = [v for v in need if v is not None]
            row[f"labels→{int(tg * 100)}%"] = float(np.mean(got)) if got else np.nan
            row[f"reached {int(tg * 100)}% (seeds)"] = f"{len(got)}/{len(rs)}"
        rows.append(row)
    res = pd.DataFrame(rows)
    hi = f"labels→{int(max(cfg.targets) * 100)}%"
    if "random" in set(res.strategy) and res.loc[res.strategy == "random", hi].notna().all():
        base = float(res.loc[res.strategy == "random", hi].iloc[0])
        res["saving_vs_random"] = 1 - res[hi] / base
    res.to_csv(out / "tables" / "strategies.csv", index=False)
    report.curves_plot(runs, full, out / "figures" / "learning_curves.png")

    # %% Export + report | Classifier trained on the labels the best strategy chose (budget reached), as `.pth`; report; optional Hub upload; copy to the bucket.
    best = res.sort_values("aulc").iloc[-1]["strategy"]
    order = runs[best][0]["order"]
    clf = al.estimator(cfg.C, cfg.seed).fit(X[order], y[order])
    torch.save(dict(coef=torch.tensor(clf.coef_), intercept=torch.tensor(clf.intercept_), classes=clf.classes_.tolist(),
                    labels=list(cfg.labels), embedder=cfg.embedder, strategy=best, n_labels=len(order),
                    test_macro_f1=float(runs[best][0]["f1"][-1])), out / "model" / "active_learning_classifier.pth")
    s = dict(init=cfg.init_labels, batch=cfg.batch, budget=cfg.budget, embedder=enc.name, seeds=cfg.seeds, n_train=len(y),
             full_f1=full, best=best, results=res.to_dict("records"), device="cuda" if torch.cuda.is_available() else "cpu",
             runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report.build(out, s, data_tab, res)
    import shutil
    shutil.copy(out / "tables" / "strategies.csv", out / "report" / "strategies.csv")
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
    log.info("DONE in %.1f min | best strategy %s", s["runtime_min"], best)
    return s
