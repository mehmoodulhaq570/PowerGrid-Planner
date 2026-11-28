# Model Card — FEEDER-24

## Data preparation
- Meter time shifted from UTC to PKT (+5 h). Exact duplicates dropped (2,273 train, 495 test).
- 7 feeders reported kW for part of train (35,684 readings). Fixed per period, divided by 1000.
- Each feeder-hour labelled: ok, missing, off (load 0 and voltage 0), partial (shed or trip for part
  of the hour), pickup (first hour back), stuck (repeated value), outlier, rearranged.
- Task B target = `ok` hours only (370k hours). Off, partial and pick-up hours are not demand.
- Pick-up measured in data: × 1.118 / 1.234 / 1.365 for k = 1 / 2 / 3, which matches replay rule 3.
- F12 split into F12 + F40 on 2026-02-01. Old F12 level not used as target.
- Train `complaints_24h` includes the block's own trip (leak). Replaced by the previous day's block 3
  value, which matches the test 00:00 snapshot.
- History gaps filled for features only: short gaps (≤ 2 h), same-hour median, day-profile
  interpolation. Train fill uses the past only.
- Details: `dataset/DATA_CLEANING.md`.

## Validation approach and results
- Every example copies the test setup: 7 days of history → 1 target day (`src/features.py`).
  Train uses a sliding window over every day; test uses its 15 windows. Same feature code for both.
- Fold A: target days Jul–Oct 2025 (same season as test), training on all other days with a 7-day gap.
- Fold B: target days May–Jun 2026, training only on days before 23 Apr 2026 (pure forward).
- Train (Jul–Oct 2025) and test features have similar means (level, shed hours, trips, weather).
- Scored on trusted (`ok`) hours only, because other hours have no true demand.
- Baselines (Task B RMSE, MW): same hour 7 days ago 0.725 / 0.968, 7-day same-hour median 0.772 / 0.994 (fold A / B).
- Baselines (Task A ROC-AUC): trips in last 7 days 0.685 / 0.700, complaints 0.613 / 0.620.

**End-to-end backtest (`src/backtest.py`)**: 4 hidden test cases × 10 windows cut from the raw training
data in the exact test layout (raw UTC meter rows, kW periods, duplicates, noisy forecast weather,
answers hidden). Each case runs the full pipeline as a new folder and is scored like the leaderboard.
Models used are trained without the case's period. All hours are scored (off hours use rebuilt demand).

| | A AUC | A F1 | B RMSE all hours | B RMSE measured | B R² | C cost vs shed-nothing |
|---|---|---|---|---|---|---|
| Mean of 4 cases | 0.776 | 0.309 | 0.545 MW | 0.405 MW | 0.915 | −72% |
| Std | 0.014 | 0.044 | 0.064 | 0.041 | 0.011 | 0.019 |

Scores are stable across cases, so the 5 public and 10 hidden windows should score alike.
The backtest found one bug: a feeder with no usable history got a 0 MW forecast. Fixed with a
fallback to the feeder's typical month × hour demand. It did not affect the real test.

## Model choices and tuning
**Task B (demand), `src/train_b.py`:** LightGBM regression on the trusted `demand` hours.
- Params: learning rate 0.05, 63 leaves, min 100 rows per leaf, 80% feature/row sampling, L2 1.0.
  Number of trees from early stopping on the folds (×1.1), final model 886 trees on all data.
- Variants tried (RMSE fold A / B): raw MW target without feeder id 0.348 / 0.444; raw + feeder id
  0.346 / 0.438; relative target (÷ 7-day level) + feeder id 0.344 / 0.440.
  **Chosen: average of raw + relative, 0.341 / 0.431** (better than each alone on both folds).
  886 and 1,489 trees.
- Against the best simple rule (same hour 7 days ago, 0.725 / 0.968), error is cut by about 52–55%.
  R² 0.960 / 0.946. Out-of-fold RMSE over all training days: 0.336.
- Top features: 7-day same-hour mean, same hour 7 days ago, 7-day max, weekday, feeder, holiday.

**Task A (trip risk), `src/train_a.py`:** LightGBM binary classifier per feeder × day × block.
- Params: learning rate 0.03, 15 leaves, min 200 rows per leaf, L2 5.0. Final model 192 trees.
- Extra features: Task B out-of-fold forecast per block (peak ÷ capacity), feeder and feeder × block
  long-run trip rate (smoothed, computed from training days only).
- ROC-AUC fold A / B: 0.770 / 0.805 (best simple rule: 0.695 / 0.700). PR-AUC 0.256 / 0.387.
- Kept: 6 trip-history features (same block yesterday, last 3 days, days with a trip, blocks since
  last trip, hours off yesterday, lowest voltage), +0.004 AUC on both folds. Average of 3 seeds.
- Rejected: `scale_pos_weight` (AUC 0.763 / 0.800, worse on both folds).
- `complaints_prev` adds nothing (0.766 / 0.799 with it), so it was dropped. Yesterday's trips
  already carry that signal.
- Top features: feeder × block trip rate, forecast peak ÷ capacity, trips yesterday, temperature, wind.

## Classification cut-off (Task A)
- `trip_flag = 1` if `trip_prob >= 0.135`. Chosen before any test score: the threshold with the best
  F1 on the validation predictions of both folds pooled (F1 0.334; fold A 0.290, fold B 0.384).
- Honest check (choose on one fold, score on the other): F1 0.366 and 0.279.
- At the cut-off: fold A precision 0.24, recall 0.37 (TP 396, FP 1,262, FN 673);
  fold B precision 0.30, recall 0.54 (TP 445, FP 1,046, FN 380).
- Stored in `models/task_a_meta.json` and never tuned on the scoreboard.

## Safety margin for the shedding plan (Task C)
- Planner (`src/planner.py`): hour by hour per station, tries every on/off combination of the
  non-critical feeders (max 256) and keeps the cheapest that fits under `available_mw / (1 + margin)`.
  Cost = forecast × weight, +15 for a 3rd hour in a row, +15 past 6 hours a day. Pick-up of feeders
  coming back is included. Critical feeders are never shed.
- Margin chosen with our replay simulator (`src/replay.py`, all 6 rules, unit-tested) on 920
  validation station-days (`src/tune_c.py`): Task B out-of-fold forecast, rebuilt true demand,
  supply made as tight as the test supply (test supply / forecast: median 0.95, 61% of hours below 1).
- **Margin = 8%**, best on both folds.
- **Spread = 2.0**: shedding a feeder costs 2 extra per hour it was already off today, so cuts are
  spread and fewer feeders pass the 6-hour limit. Validation cost 267,163 vs 276,435 without spread
  (better on both folds), 943,731 for shedding nothing (−72%), 122,266 with a perfect forecast.

## Model size and full run time
- Model files: Task B 5.3 MB, Task A 0.35 MB, Task C is rules + one number (margin).
- Full test run (`python src/predict.py dataset/raw/test outputs`): about 21 s on a laptop CPU,
  cleaning to the 3 CSVs.
- Training: cleaning about 10 s, features 5 s, Task B about 6 min (with validation and OOF),
  Task A about 20 s, margin tuning about 50 s.
