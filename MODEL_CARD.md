# Model Card — FEEDER-24

The main version is **version 5** (28 Dec 2026, after the competition, never submitted). The competition version,
Submission #4, is described further down and kept in `submissions/sub4/`.

## Version 5 in short
- **Data preparation:** as below, plus: hours after an outage are divided by the restart surge (× 1.12 / 1.24 / 1.36, also
  after half-hour outages) and used as history. About 2,300 half-hour outages missing from the logs are detected.
- **Validation:** the same two folds and 4 backtest cases as below. Fitted numbers never use the held-out period.
- **Task B, `src/normal_model.py`, `features_b2.py`, `predict_b2.py`:** demand formula (feeder shape by hour, cooling ×
  humidity, day type, holiday, growing rooftop solar), level from the last 7 days, 200 small correction trees.
  RMSE 0.307 / 0.367 MW, R² 0.968 / 0.962. Backtest 0.350 MW on measured hours.
- **Task A, `src/hazard.py`:** ridge logistic hazard per hour, about 50 numbers. AUC 0.779 / 0.821, backtest 0.791.
- **Cut-off (Task A):** 0.18, best F1 on both folds pooled. F1 0.295 / 0.422, backtest 0.329.
- **Safety margin (Task C), `src/planner_next.py`:** no fixed margin. Whole-day search, judged on about 480 past error
  days, scaled with today's load and × 1.1 (chosen on validation). Backtest cost 9,262 on corrected demand
  (Submission #4: 12,579) and 14,278 on the original answers (14,902).
- **Size and run time:** 4.9 MB, about 60 s for the 15 test windows on one CPU core.
- **Limits:** see `experiments/v5/RESULT.md`.

# Submission #4 (competition version)

Paths such as `models/...` in this part mean `submissions/sub4/models/...`.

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
| Mean of 4 cases | 0.782 | 0.300 | 0.545 MW | 0.405 MW | 0.915 | −73% |
| Std | 0.017 | 0.052 | 0.064 | 0.041 | 0.011 | 0.015 |

Measured after the event with the Submission #4 setup (hour-level Task A, risk-aware Task C). The previous
block model had AUC 0.776 and F1 0.309.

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
- Search (`src/model_search.py b`, RMSE fold A / B): 8 other LightGBM settings, none better than the
  current one on both folds; XGBoost 0.348 / 0.440; Ridge 0.630 / 0.781; current blend + 20% XGBoost
  0.340 / 0.430 (−0.001 MW, not worth a third model type). Full table: `results/MODEL_SEARCH_B.md`.

**Task A (trip risk), `src/train_a_hourly.py` (final):** hour-level LightGBM (3 seeds) predicts that a trip starts in each hour; block probability = 1 − ∏(1 − p_hour) over its 6 hours. Hour rows carry that hour's forecast load ÷ capacity and weather plus the block's trip history. AUC 0.772 / 0.808 vs 0.770 / 0.805 for the block model below (better on both folds). Tried and rejected: one hourly model per trip cause (0.769 / 0.810, worse on fold A), blends of hourly + block model (weaker than hourly alone), trip-cause history features (+0.000 / +0.000). The block model `src/train_a.py` (described next) is the previous version.

**Previous Task A block model, `src/train_a.py`:** LightGBM binary classifier per feeder × day × block.
- Params (submitted): learning rate 0.03, 15 leaves, min 200 rows per leaf, 80% features / rows
  per tree, L2 5, 196 trees on all data.
- Tuning search (`src/model_search.py a`, 30 random settings): best AUC 0.771 / 0.810 vs 0.770 / 0.805.
  Built and tested as a full submission (`experiments/sub3_hybrid/`): backtest AUC 0.778 vs 0.776
  (better in 2 of 4 cases) but F1 0.301 vs 0.309 (worse in all 4). Not a clear win, so not submitted.
- Other model types tried on the same folds (AUC fold A / B): XGBoost 0.770 / 0.806, logistic
  regression 0.757 / 0.789, rank blends of LightGBM + XGBoost no better than LightGBM alone.
  Full table: `results/MODEL_SEARCH_A.md`.
- Rejected: target-day station shedding as a feature (AUC 0.770 / 0.810, no gain; and training has no
  station supply file, so it could not be built the same way for train and test).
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
- `trip_flag = 1` if `trip_prob >= 0.145`. Chosen before any test score: the threshold with the best
  F1 on the validation predictions of both folds pooled (F1 0.336; fold A 0.288, fold B 0.393).
- At the cut-off: fold A precision 0.26, recall 0.33 (TP 351, FP 1,020, FN 718);
  fold B precision 0.33, recall 0.49 (TP 405, FP 829, FN 420).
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

**Submitted (Submission #3): risk-aware planner on top of the greedy one (`src/planner_risk.py`).**
- For each station-day, make candidate plans with the greedy planner (margins 0–20%, spread 0 or 2).
- Make 40 demand scenarios: forecast + the forecast errors of one whole past day for the same
  feeders and hours, so errors keep their real links across feeders and hours. Errors are Task B
  out-of-fold errors on training days (`models/task_c_resid.parquet`), scaled by 1.3.
- Replay each candidate on every scenario with the 6 rules. Keep the plan with the lowest mean cost.
- Validated with `src/tune_c_risk.py` on the same 920 station-days. Scenarios for a day only use
  errors from days more than 7 days away. Total cost (greedy 267,163):

  | Error scale | Fold A | Fold B | Total |
  |---|---|---|---|
  | greedy (Submission #2) | 166,035 | 101,128 | 267,163 |
  | 1.0 | 161,234 | 99,163 | 260,398 (−2.5%) |
  | **1.3 (chosen)** | 162,382 | 96,699 | **259,081 (−3.0%)** |
  | 1.6 | 163,632 | 97,569 | 261,201 (−2.2%) |

- Backtest (held-out models, error pool without the case period): cost 14,235 / 14,073 / 16,501 /
  14,797 vs greedy 14,742 / 15,318 / 16,789 / 15,515. Better in all 4 cases; saving vs shed-nothing
  0.730 vs 0.717. With scale 1.0 one May–Jun case was worse (+4%), which is why 1.0 was not used.
- Not used: local search (flip single feeder-hours). 256,101 on validation, but not checked on the
  backtest in time.
- The chosen scale and on/off of local search were picked on our validation only, never on the
  scoreboard. If `task_c.json` has no `planner` key, `src/predict.py` falls back to the greedy plan.

## Model size and full run time
- Model files: about 17 MB in total. Task B 14.3 MB (raw 5.3 + relative 9.0), Task A 1.0 MB (hourly, 3 seeds),
  Task C 1.9 MB (error pool) + settings in `task_c.json`.
- Full test run (`python src/predict.py dataset/raw/test outputs`): about 1 minute on a laptop CPU
  (about 20 s for A and B, the rest is the Task C scenario replay). Same run from the app:
  `python -m streamlit run frontend/app.py`.
- Training: cleaning about 10 s, features 5 s, Task B about 6 min (with validation and OOF),
  Task A about 20 s, margin tuning about 50 s, risk planner check about 2–3 min
  (`python src/tune_c_risk.py 40 --no-local --scale=1.3 --save`).

## Final submission
- Submission #4 (final): Task A = hour-level model (above), Task B = Submission #2 models,
  Task C = risk-aware planner as in Submission #3. Only Task A differs from Submission #3.
- CSVs in `submissions/sub4/outputs/`, made by `python src/predict.py <test_folder> <out_folder> submissions/sub4/models`;
  the app gives the same files with Submission #4 picked under Models.
- Public points so far: Sub #1 11.56 / 13.30 / 22.62, Sub #2 11.55 / 13.40 / 22.47,
  Sub #3 11.55 / 13.40 / 22.58. Recorded only; no choice was made from them.
- Every number comes from code. No hand edits.
