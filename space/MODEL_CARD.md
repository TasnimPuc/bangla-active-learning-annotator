---
language: [bn]
tags: [active-learning, modal, annotation, text-classification, sentiment-analysis, bangla, multilingual-e5]
datasets: [khondoker/SentNoB]
license: mit
---
# Bangla sentiment classifier trained with active learning

`active_learning_classifier.pth` holds:
- the logistic-regression weights (`coef`, `intercept`, `classes`) over `intfloat/multilingual-e5-base` embeddings
  (with the `query: ` prefix, L2-normalised);
- the label names, the query strategy that chose its training comments, the number of labels used, and its test
  macro-F1.

It was trained on only the comments that the best modAL strategy selected from SentNoB. The learning curves
against random sampling are in `results/REPORT.md` of the GitHub repo. The SentNoB data (CC BY-ND 4.0) is not
included.
