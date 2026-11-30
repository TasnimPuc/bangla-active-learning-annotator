# Smart Annotation Tool — active-learning benchmark

Simulated annotation on SentNoB (Bangla sentiment): the "annotator" answers with the gold label, starting from
20 random labels and adding 20 per round up to 1000. Classifier: logistic regression on
`intfloat/multilingual-e5-base` embeddings, retrained every round; scored on the official test split. 5 seeds per
strategy. With **all 12,575 training labels** the same classifier reaches macro-F1 **0.633**.
Runtime 0.3 min (cuda).

## Data
| split   |     n |   neutral |   positive |   negative |   mean_words |
|:--------|------:|----------:|-----------:|-----------:|-------------:|
| train   | 12575 |      2894 |       5133 |       4548 |         15.3 |
| val     |  1567 |       354 |        623 |        590 |         16   |
| test    |  1586 |       361 |        654 |        571 |         15.2 |

## Strategies
*AULC* = area under the learning curve (mean macro-F1 over the label budget); *labels→90 % / 95 %* = labels
needed to reach that share of the full-data macro-F1 (mean over seeds that reach it); *saving* = fewer labels than
random sampling for the same 95 % level.

| strategy         |   aulc |   aulc_std |   f1@100 |   f1@200 |   f1@500 |   f1@1000 |   labels→90% | reached 90% (seeds)   |   labels→95% | reached 95% (seeds)   |   saving_vs_random |
|:-----------------|-------:|-----------:|---------:|---------:|---------:|----------:|-------------:|:----------------------|-------------:|:----------------------|-------------------:|
| random           |  0.588 |      0.003 |    0.549 |    0.572 |    0.595 |     0.609 |          192 | 5/5                   |          536 | 5/5                   |              0     |
| least_confidence |  0.569 |      0.006 |    0.531 |    0.552 |    0.576 |     0.601 |          344 | 5/5                   |          835 | 4/5                   |             -0.558 |
| margin           |  0.579 |      0.004 |    0.513 |    0.558 |    0.594 |     0.61  |          268 | 5/5                   |          616 | 5/5                   |             -0.149 |
| entropy          |  0.572 |      0.012 |    0.528 |    0.552 |    0.58  |     0.596 |          340 | 5/5                   |          610 | 4/5                   |             -0.138 |
| ranked_batch     |  0.571 |      0.01  |    0.503 |    0.55  |    0.585 |     0.604 |          316 | 5/5                   |          715 | 4/5                   |             -0.334 |

![curves](figures/learning_curves.png)

## Notes
- Query strategies come from modAL: least confidence, margin and entropy are uncertainty sampling; *ranked_batch*
  balances uncertainty with diversity inside each batch (Cardoso et al. 2017).
- The Streamlit tool uses the same loop with a human in place of the oracle.
