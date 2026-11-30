# Smart Annotation Tool — active learning for Bangla text 🏷️

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bangla-active-learning-annotator/main/.github/health/badge.json)

A labelling tool for Bangla text where **the model decides what you label next**: it always shows the texts it would
learn the most from, suggests a label with its confidence, and retrains after every click. A Kaggle benchmark
measures how many labels this saves.

## The tool (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
1. Upload a CSV (choose the text column) or a TXT file with one text per line.
2. Type your labels, e.g. `neutral, positive, negative` or `spam, ham`.
3. Label what it shows.
   - **Choosing the next texts:** random until every label has been used, then the chosen modAL strategy (margin,
     least confidence, entropy, ranked batch, or random).
   - **Model suggestions:** each text shows the current model's guess and its confidence. A running cross-validated
     accuracy is shown at the top.
   - **Saving:** progress is written to `annotations/<file>.json` after every click, so a reload continues.
4. Download the labelled CSV. You can include the model's high-confidence auto-labels, marked `source=model`.

Embeddings come from `intfloat/multilingual-e5-base`. The classifier is a logistic regression, so retraining takes
milliseconds.

## The benchmark (Kaggle, ~15–25 min)
Simulated annotation on SentNoB (noisy Bangla sentiment, ~12.6 k training comments). The "annotator" answers with
the gold label. Each strategy starts from 20 labels and adds 20 per round up to 1 000, over 5 seeds. Strategies:
**random**, **least confidence**, **margin**, **entropy** and **ranked batch** (uncertainty + diversity). The report
gives:
- learning curves;
- area under the curve;
- macro-F1 at 100 / 200 / 500 / 1 000 labels;
- labels needed to reach 90 % and 95 % of the all-labels macro-F1;
- labels saved against random sampling.

Embeddings and every finished (strategy, seed) run are cached in your GCS bucket (created on first use), so a
restart continues.

1. Import `notebooks/kaggle_run.ipynb` and set Internet On. A GPU is optional.
2. Optional: add the GCS add-on and keep `project_id`; add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Model file
- `active_learning_classifier.pth`: logistic-regression weights over e5 embeddings, with the labels, the strategy,
  the number of labels and the test macro-F1.

## Results
See **[results/REPORT.md](results/REPORT.md)**: the strategy table and the learning-curve chart.

## Local / CI
```bash
python -m pytest -q             # strategies, modAL shim, session persistence, pipeline + notebook (offline)
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Notes & licences
- **modAL:** MIT. modAL 0.4.2 passes `force_all_finite`, which scikit-learn 1.6 renamed; `src/al.py` patches this
  at run time.
- **SentNoB:** Islam et al., Findings of EMNLP 2021, CC BY-ND 4.0. It is used for the benchmark only and is not
  redistributed.
- **multilingual-e5-base:** MIT.
