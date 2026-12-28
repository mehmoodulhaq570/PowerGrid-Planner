# Task A next: a compact hazard model (28 Dec 2026)

**Result: a small but consistent AUC gain, from a logistic hazard model with about 50 numbers (2 KB, no LightGBM).**
AUC is better on both folds, on the backtest mean and on two periods no choice used. With a fixed cut-off, F1 is higher on the folds and the backtest
but not on the extra periods, so an F1 gain is not proven.
Nothing in `src/`, `models/`, `outputs/` or `backtest/` was changed.

| | Submission #4 | New | Change (95% range, paired bootstrap by date) |
|---|---|---|---|
| Fold A AUC | 0.7715 | **0.7771** | +0.0056 [+0.0012, +0.0104] |
| Fold B AUC | 0.8078 | **0.8149** | +0.0071 [+0.0022, +0.0117] |
| Mar-Jun 2025 AUC (no fold) | 0.7753 | **0.7848** | +0.0095 [+0.0037, +0.0158] |
| Nov 2025-Apr 2026 AUC (no fold) | 0.7292 | **0.7399** | +0.0107 [+0.0046, +0.0166] |
| Backtest AUC, mean of 4 cases | 0.7820 | **0.7871** | pooled +0.0050 [-0.0010, +0.0109] |
| Backtest F1, fixed cut-off | 0.300 | **0.317** | better in 3 of 4 cases |
| Pooled fold F1 | 0.337 | **0.348** | cut-off 0.175 |
| F1 on the two extra periods, fixed cut-off | 0.305 / 0.158 | 0.299 / 0.157 | no gain (expected-F1 rule: 0.305 / 0.205) |

Submission #4 is refitted here with the fixed final number of trees (186). With early stopping on the validation
fold, as in `src/train_a_hourly.py`, it gets 0.7717 / 0.8081. The hazard model has no early stopping.

## Step 1. How the trips are made
Observed / expected trips on training data. All four causes have the same pattern, so cause carries nothing.

| Driver | Shape found | Before |
|---|---|---|
| Earlier trip | Hazard x2.6 for a flat 48 hours, then back to normal at once. Not a decay, and more trips in the window hardly add | Trip counts per day and per 6-hour block, so the edge was blurred |
| Load / capacity | Flat below about 0.7, then steep | Learned roughly |
| Storm hour (wind above 35 km/h) | x5.8. No training hour lies between 34 and 38 km/h, so forecast noise does not blur it | Learned roughly |
| Rain (8 mm/h or more) | x2.7 | Same |
| Heat above 41 C | x2.4, smoothed for forecast error | Same |
| Back from shedding | Higher load after the switch-on, so more trips near capacity | Not used |
| Feeder | Large differences no static column explains (F04, F12, F05 highest), stable over time | Rate mixed with load and past trips |

The first look used all days. `check_shapes.py` repeats it on the training part of each fold alone
(change in log-likelihood against the chosen value; negative = worse):

| | Fold A training days | Fold B training days |
|---|---|---|
| Window 24 / 36 / 47 / **48** / 49 / 60 / 72 h | -150 / -83 / -7 / **0** / -10 / -49 / -87 | -164 / -71 / -9 / **0** / -10 / -60 / -105 |
| Storm above 20 / 25 / **35** / 45 km/h | -31 / -8 / **0** / -3 | -45 / -10 / **0** / -8 |
| Heat above 38 / 40 / **41** / 42 C | -24 / -10 / **0** / -6 | -9 / -4 / **0** / -3 |

## Step 2. Hazard model (`hazard.py`)
Ridge logistic regression per feeder-hour. Trips earlier on the target day are unknown, so the block probability
carries the chance that a first trip has already opened the 48-hour window.

| Version | Fold A | Fold B | Kept |
|---|---|---|---|
| Submission #4 | 0.7715 | 0.8078 | |
| Core | 0.7768 | 0.8138 | yes |
| + back from shedding, yes/no | 0.7771 | 0.8150 | replaced by the next row |
| + back from shedding, by size (`pickup2`) | 0.7771 | 0.8153 | yes |
| + own indicator for a missing forecast | 0.7771 | 0.8149 | yes, see below |
| + shed this hour | 0.7767 | 0.8155 | no, worse on A |
| + summer / holiday | 0.7770 / 0.7765 | 0.8134 / 0.8139 | no, not better on both |
| + night / low load | 0.7774 / 0.7769 | 0.8139 / 0.8138 | no, tiny and no reason for it |
| Feeder spread 0.4 / 1.2 (used: 0.7) | 0.7765 / 0.7767 | 0.8139 / 0.8137 | no |

**Missing forecast.** F12 has no usable demand before Feb 2026. The first version read that as zero load, so the
F12 effect came out too high (1.30, now 1.16). This is a correction, not a gain: fold B drops by 0.0004.

**Ceiling.** If the model's own probabilities were exactly true, it would score about 0.789 / 0.815.
Little is left to win.

## Step 3. Trees (`run_gbm.py`, 3 seeds)
Compared with the hazard model at 0.7771 / 0.8150 (yes/no version of the shedding feature).

| Version | Fold A | Fold B | 50/50 blend with hazard |
|---|---|---|---|
| Current trees + exact 48-hour flag | 0.7716 | 0.8094 | 0.7762 / 0.8143 |
| + monotone constraints | 0.7717 | 0.8094 | 0.7762 / 0.8144 |
| + monotone, noisy weather in training | 0.7720 | 0.8090 | 0.7764 / 0.8143 |
| Extra-trees + 48-hour flag | 0.7712 | 0.8110 | 0.7759 / 0.8151 |
| 50 / 150 small trees on top of the hazard | 0.7769 / 0.7765 | 0.8137 / 0.8132 | 0.7772 / 0.8146 (50 trees) |

No blend is clearly better on both folds, so the hazard model is used alone. CatBoost and DART were not run:
trees on top of the hazard model had nothing left to learn.

## Step 4. Cut-off rule (`run_f1.py`)
F1, cut-off chosen on one fold and scored on the other (A to B / B to A):

| Rule | Submission #4 | New |
|---|---|---|
| Best cut-off on the other fold | 0.375 / 0.288 | 0.401 / 0.279 |
| Smoothed F1 curve | 0.381 / 0.285 | 0.412 / 0.279 |
| Same share flagged | 0.385 / 0.289 | 0.410 / 0.296 |
| Half the best F1 | 0.390 / 0.260 | 0.400 / 0.274 |
| Best expected F1 over all rows, no labels | 0.382 / 0.285 | **0.419 / 0.293** |
| Best expected F1 per day | 0.372 / 0.275 | 0.402 / 0.273 |

- **Saved in the model: the fixed cut-off 0.175** (best pooled F1 on the two folds). It fits the project rule and
  works for one window. Its cross-fold F1 is better in one direction only, so the F1 gain is not proven.
- **Option: `expected_f1_cut`** picks the cut-off with the best expected F1 from the folder's own probabilities.
  Better than Submission #4 in both directions and in all 4 backtest cases ("same share flagged" also is on the folds). But the cut-off then depends on which windows are in the
  folder, and it is not a number chosen on validation, as `CLAUDE.md` asks. That is the owner's decision.

## Step 5. Backtest (`run_backtest.py`, models without the case period, run twice)

| Case | AUC now | AUC new | F1 now | F1 new, fixed | F1 new, expected-F1 rule |
|---|---|---|---|---|---|
| case1_JulOct25 | 0.7695 | 0.7757 | 0.268 | 0.276 | 0.287 |
| case2_JulOct25 | 0.7957 | 0.8018 | 0.246 | 0.243 | 0.251 |
| case3_MayJun26 | 0.7970 | 0.8050 | 0.358 | 0.403 | 0.417 |
| case4_MayJun26 | 0.7659 | 0.7658 | 0.327 | 0.347 | 0.360 |
| Mean | 0.7820 | **0.7871** | 0.300 | **0.317** | 0.329 |

Run 1, before the F12 correction (cut-off 0.165): AUC 0.7873, F1 0.319 fixed / 0.332 rule.

## Limits
- The backtest days lie inside the two folds, so the backtest is not separate evidence. The two extra periods were
  used for no choice, but the first look at the shapes did include them.
- Expect about +0.005 to +0.010 AUC on many windows. 5 public windows have noise of about 0.05, so one board score
  could still go down.
- On the real test folder: rank correlation with Submission #4 is 0.954, 198 flags against 277 (156 with the rule).

## Commands
From the repo root. `OOF` is an out-of-fold Task B file with `date, feeder_id, hour, pred_oof`; `TMP` is a scratch folder.
```
python experiments/a_next/task_a_next.py --oof OOF                                              # final model, about 25 s
python experiments/a_next/task_a_next.py --oof OOF --exclude 2025-06-23 2025-11-08 --out DIR    # leave a period out
python experiments/a_next/baseline.py TMP OOF          # Submission #4 on the folds, needed by the next three
python experiments/a_next/run_hazard.py TMP OOF
python experiments/a_next/run_gbm.py TMP OOF
python experiments/a_next/run_f1.py TMP OOF
python experiments/a_next/check_shapes.py OOF
python experiments/a_next/run_other_periods.py OOF
python experiments/a_next/run_backtest.py TMP OOF
python experiments/a_next/check_test_folder.py
```
To use it: `a, prob = task_a_next.predict_a(fa, fb, pred_b, load_model(DIR), res["trips"])`. Same inputs and output as
`predict.predict_a`, plus the cleaned trip log, because the 48-hour window needs trip hours. With a new demand
forecast, retrain with its out-of-fold file.
