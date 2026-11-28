# Task A improvement attempt (28 Nov 2026, 17:05-17:15)

Goal: raise Task A AUC. Rule: keep a change only if AUC is better on both folds.

## 1. Complaints column (`complaints_check.py`)
- Test `complaints_24h` is one value per feeder-day (same in all 4 blocks).
- It follows trips on the day BEFORE the target day very closely: correlation 0.82,
  mean 7.2 after a trip day vs 1.7 otherwise. So it is the honest "yesterday" value.
- That equals our leak-free `complaints_prev`, which added nothing (yesterday's trips carry the signal).
- Result: no big gain possible from complaints.

## 2. Extra features (`feat_batch.py`, 3 seeds, submitted params)
| Features | AUC fold A | AUC fold B | Keep? |
|---|---|---|---|
| current (submitted) | 0.7702 | 0.8046 | - |
| + feeder x month trip rate | 0.7515 | 0.7922 | no (overfits) |
| + interactions (heat x load, wind x rate, trips x rate, block/feeder rate ratio) | 0.7693 | 0.8067 | no (worse on fold A) |
| + all of the above | 0.7460 | 0.7940 | no |

Earlier, also no clear win: tuned LightGBM, XGBoost, logistic regression, blends,
target-day station shedding (see results/MODEL_SEARCH_A.md and MODEL_CARD.md).

## Verdict
No change improves AUC on both folds. Task A stays as in Submission #3.
