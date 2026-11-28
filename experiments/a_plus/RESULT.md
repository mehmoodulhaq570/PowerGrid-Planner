# a_plus: Task A improvement try (28 Nov, 17:05)

Goal: about +1.5 points on A. Judged only on our two validation folds, never on the scoreboard.
Run: `python exp_a.py` (log in exp_a.log). Baseline = Sub #2 setup (AUC 0.7702 / 0.8046).

| Variant | AUC fold A | AUC fold B | Better on both? |
|---|---|---|---|
| base (Sub #2) | 0.7702 | 0.8046 | - |
| + feeder id (categorical) | +0.0008 | +0.0000 | yes, tiny |
| + feeder weather rates | -0.0003 | -0.0023 | no |
| slower LightGBM | +0.0010 | +0.0001 | yes, tiny |
| logistic regression | -0.0133 | -0.0157 | no |
| rank blend 0.8 LGB + 0.2 logistic | +0.0012 | +0.0010 | yes, best |

Best gain is +0.001 AUC, about +0.02 points with A = 15 x AUC. Far from +1.5.
The 10 hidden windows have only about 85 positive rows, so the noise in test AUC (about 0.03) is much bigger than this gain.

F1 cut-off, honest cross-fold (choose on one fold, score on the other):

| Rule | A -> B | B -> A |
|---|---|---|
| global cut-off (Sub #2 way) | 0.366 | 0.279 |
| cut-off per block | 0.352 | 0.289 |
| flag top share of rows | 0.385 | 0.288 |

Flagging a fixed share of rows is better in both directions (+0.02 / +0.01 F1). It only matters if F1 counts in the score;
our best-fit formula says the score is AUC only.

Decision: no new submission. The gains are too small to be sure they are real.
