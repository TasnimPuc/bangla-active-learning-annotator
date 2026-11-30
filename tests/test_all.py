"""Offline tests: synthetic 3-class Bangla data + hashed n-gram embeddings. modAL compatibility shim, every query
strategy, uncertainty sampling beating random on a clean problem, the annotation session (persistence, auto-label,
export) and the full pipeline / notebook with cached runs."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config

POS = ["দারুণ", "অসাধারণ", "চমৎকার", "ভালো", "সুন্দর", "ধন্যবাদ"]
NEG = ["বাজে", "খারাপ", "জঘন্য", "বিরক্তিকর", "ফালতু", "লজ্জা"]
NEU = ["আজ", "কাল", "খবর", "মিটিং", "বাজার", "অফিস", "রাস্তা", "বাসা", "সময়", "দেখা", "গাড়ি", "স্কুল", "নদী", "বই"]


def write_data(root: Path, n=(1500, 150, 400)):
    root.mkdir(parents=True, exist_ok=True)
    r = random.Random(0)
    for name, k in zip(("Train.csv", "Val.csv", "Test.csv"), n):
        rows = []
        for _ in range(k):
            lab = r.randrange(3)
            w = [r.choice(NEU) for _ in range(r.randint(3, 8))]
            if lab:
                w.insert(r.randrange(len(w)), r.choice(POS if lab == 1 else NEG))
            rows.append(dict(Data=" ".join(w), Label=lab))
        pd.DataFrame(rows).to_csv(root / name, index=False)


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "data")], normalize=False, seeds=2, init_labels=12, batch=12,
                budget=120, local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


def test_strategies_on_clean_problem():
    from src.al import aulc, full_data_f1, labels_to_reach, simulate
    r = np.random.default_rng(0)
    w = r.standard_normal((16, 3))
    X, Xt = r.standard_normal((1500, 16)), r.standard_normal((400, 16))
    y, yt = (X @ w).argmax(1), (Xt @ w).argmax(1)
    res = {s: simulate(X, y, Xt, yt, s, 0, 15, 15, 150, 2.0) for s in ("random", "least_confidence", "margin", "entropy", "ranked_batch")}
    assert all(r_["n"][0] == 15 and r_["n"][-1] == 150 and len(set(r_["order"])) == 150 for r_ in res.values())
    assert aulc(res["margin"]["n"], res["margin"]["f1"]) > aulc(res["random"]["n"], res["random"]["f1"])
    full = full_data_f1(X, y, Xt, yt, 2.0)
    assert full > 0.9 and labels_to_reach([10, 20], [0.5, 0.9], 0.8) == 20 and labels_to_reach([10], [0.1], 0.8) is None


def test_session_persists_and_resumes(tmp_path):
    from src.al import Session
    r = np.random.default_rng(1)
    X = r.standard_normal((300, 8))
    y = (X[:, 0] > 0).astype(int)
    path = tmp_path / "a.json"
    S = Session([f"t{i}" for i in range(300)], X, ["no", "yes"], path, "margin")
    assert S.predict(0) == (None, None) and len(S.next_batch(4)) == 4
    for _ in range(5):
        for i in S.next_batch(4):
            S.label(i, int(y[i]))
    S.skip(S.next_batch(1)[0])
    S2 = Session([f"t{i}" for i in range(300)], X, ["no", "yes"], path, "margin")          # reload = continue
    assert S2.given == S.given and S2.skipped == S.skipped and S2.predict(0)[0] in (0, 1)
    assert not set(S2.next_batch(5)) & (set(S2.given) | S2.skipped)
    ex = S2.export(include_auto=True, threshold=0.6)
    assert set(ex.source) == {"human", "model"} and (ex.source == "human").sum() == 20
    S3 = Session([f"t{i}" for i in range(300)], X, ["a", "b", "c"], path)                    # other labels = new project
    assert not S3.given


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(tmp_path, mode):
    from src.embed import HashEncoder
    write_data(tmp_path / "data")
    cfg = _cfg(tmp_path)
    if mode == "run":
        from src.pipeline import run
        s = run(cfg, encoder_factory=HashEncoder)
        s2 = run(cfg, encoder_factory=HashEncoder)                                          # cached runs -> same numbers
        assert pd.DataFrame(s2["results"]).aulc.tolist() == pd.DataFrame(s["results"]).aulc.tolist()
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from nbsteps import exec_steps
        s = exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg, encoder_factory=HashEncoder)["result"]
    res = pd.DataFrame(s["results"]).set_index("strategy")
    assert set(res.index) == set(cfg.strategies) and res["f1@120"].between(0, 1).all() and s["full_f1"] > 0.5
    out = Path(cfg.work_dir)
    for f in ("model/active_learning_classifier.pth", "report/REPORT.md", "report/figures/learning_curves.png"):
        assert (out / f).exists(), f
    assert len(list((out / "runs").glob("*.json"))) == len(cfg.strategies) * cfg.seeds
