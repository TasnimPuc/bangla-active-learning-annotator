"""Figures + results/REPORT.md (aggregate scores only; SentNoB text is not redistributed)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def curves_plot(runs: dict, full, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name, rs in runs.items():
        n = np.asarray(rs[0]["n"])
        F = np.asarray([r["f1"] for r in rs]) * 100
        m, s = F.mean(0), F.std(0)
        ax.plot(n, m, lw=1.6 if name != "random" else 1.2, ls="--" if name == "random" else "-", label=name)
        ax.fill_between(n, m - s, m + s, alpha=0.12)
    ax.axhline(100 * full, color="#555", lw=0.8, ls=":", label="all training labels")
    ax.set_xlabel("labelled comments"); ax.set_ylabel("test macro-F1, %"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Learning curves (mean ± std over seeds)", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build(out: Path, s, data_tab, res):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in Path(out, "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    md = f"""# Smart Annotation Tool — active-learning benchmark

Simulated annotation on SentNoB (Bangla sentiment): the "annotator" answers with the gold label, starting from
{s['init']} random labels and adding {s['batch']} per round up to {s['budget']}. Classifier: logistic regression on
`{s['embedder']}` embeddings, retrained every round; scored on the official test split. {s['seeds']} seeds per
strategy. With **all {s['n_train']:,} training labels** the same classifier reaches macro-F1 **{s['full_f1']:.3f}**.
Runtime {s['runtime_min']} min ({s['device']}).

## Data
{data_tab.to_markdown(index=False)}

## Strategies
*AULC* = area under the learning curve (mean macro-F1 over the label budget); *labels→90 % / 95 %* = labels
needed to reach that share of the full-data macro-F1 (mean over seeds that reach it); *saving* = fewer labels than
random sampling for the same 95 % level.

{res.round(3).to_markdown(index=False)}

![curves](figures/learning_curves.png)

## Notes
- Query strategies come from modAL: least confidence, margin and entropy are uncertainty sampling; *ranked_batch*
  balances uncertainty with diversity inside each batch (Cardoso et al. 2017).
- The Streamlit tool uses the same loop with a human in place of the oracle.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
