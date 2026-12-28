# FEEDER-24 — System Description

Technoverse 5.0 ML competition, 28 Nov 2026. Solo entry.
**Sections 3 to 10 describe the competition version, Submission #4 (`submissions/sub4/`).** The main version is now
version 5: same cleaning, windows and app, but a demand formula (Task B), a hazard model (Task A) and a whole-day
planner (Task C). See `MODEL_CARD.md` and `experiments/v5/RESULT.md`.

This file describes the final competition system (Submission #4): data cleaning, the three task models,
validation, scores, and the app. More detail: `MODEL_CARD.md`, `dataset/DATA_CLEANING.md`.

---

## 1. Problem and outputs

40 feeders on 5 grid stations. The test has 15 windows. Each window gives 7 days of history and
1 target day.

| Task | Output | What it predicts | Scored by |
|---|---|---|---|
| A | `submission_a.csv` (row_id, trip_prob, trip_flag) | Chance of a trip per feeder × day × 6-hour block | ROC-AUC + F1 |
| B | `submission_b.csv` (row_id, demand_mw) | Hourly demand per feeder | RMSE / R² |
| C | `submission_c.csv` (row_id, shed) | Which feeders to switch off each hour | Replay cost under 6 rules |

Rules we kept: no external data, every number from code, cut-off and margin chosen on our own
validation (never on the scoreboard), max 6 submissions.

---

## 2. System overview

```
test folder ──> clean.py ──> features.py ──> Task B model ──> demand forecast ──┬──> submission_b.csv
(raw CSVs)      (fix data)    (7-day history                                     │
                               → target day)                                     ├──> Task A model ──> submission_a.csv
                                                                                 │    (uses the forecast)
                               station_supply.csv ───────────────────────────────┴──> Task C planner ──> submission_c.csv
                                                                                      (uses the forecast)
```

- One command runs everything: `python src/predict.py <test_folder> <out_dir>`.
- The app runs the same code: `python -m streamlit run frontend/app.py`.
- Only saved models in `models/` are used. Nothing is retrained at prediction time.
- Task B runs first because A and C both use its forecast.

| File | Role |
|---|---|
| `src/clean.py` | Cleans any train or test-style folder |
| `src/features.py` | Builds window features (same code for train and test) |
| `src/train_b.py` | Trains Task B |
| `src/train_a_hourly.py` | Trains Task A (final, hour-level) |
| `src/tune_c.py`, `src/tune_c_risk.py` | Choose the Task C settings on validation |
| `src/planner.py`, `src/planner_risk.py` | Task C planners |
| `src/replay.py` | Replay simulator with the 6 rules (unit-tested) |
| `src/predict.py` | Folder → 3 CSVs |
| `src/backtest.py`, `src/evaluate.py` | Our own hidden test cases |

---

## 3. Data cleaning (`src/clean.py`)

The same function cleans the training data and any test folder.

| # | Problem found | What we did | Train rows | Test rows |
|---|---|---|---|---|
| 1 | Meter time is UTC | Added 5 hours (Pakistan time) | all | all |
| 2 | Exact duplicate meter rows | Dropped | 2,273 | 495 |
| 3 | 7 feeders reported kW, not MW, for some periods | Divided by 1000, per period | 35,684 | 0 |
| 4 | Missing hours | Added back, marked `missing` | 4,741 | 992 |
| 5 | Feeder off (load 0, voltage 0) | Marked `off`, not demand | 32,218 | 8,878 |
| 6 | Feeder off for part of the hour | Marked `partial`, not demand | 21,338 | 5,727 |
| 7 | First hour back after an outage | Marked `pickup`, not demand | 19,856 | 5,388 |
| 8 | Stuck meter (same value repeated) | Marked `stuck`, not demand | 5,145 | 1,201 |
| 9 | Value above 1.5 × capacity | Marked `outlier`, not demand | 3 | 3 |
| 10 | F12 split into F12 + F40 on 2026-02-01 | Old F12 level marked `rearranged` | 5,721 | 0 |
| 11 | Shedding log in DD/MM/YYYY, slots over midnight | Parsed into minutes off per hour | 24,312 entries | 6,635 |
| 12 | Trip cause missing | Set to `unknown` (cause not used) | 892 | 243 |
| 13 | Train complaints include the block's own trip (leak) | Built leak-free `complaints_prev` | 76,572 | as given |

- Result: 370,409 trusted demand hours (81% of all hours). Only these are Task B targets.
- Pick-up measured in the data: × 1.118 / 1.234 / 1.365 for 1 / 2 / 3 hours off. This matches
  replay rule 3 (1.12 / 1.24 / 1.36).
- History gaps are filled for features only (short gaps, same-hour median, day-profile
  interpolation). Train fills use past data only.
- The test complaints value is one snapshot per feeder-day. It follows yesterday's trips closely
  (correlation 0.82), so it carries no target-day information.

---

## 4. Features (`src/features.py`)

Every training example copies the test layout: 7 days of history → 1 target day. Training uses a
sliding window over every day. The test uses its 15 windows. The same code builds both.

- **History:** same-hour median, mean, std, max and min over 7 days; lags 1, 2 and 7 days; level
  and trend; values relative to the 7-day level.
- **Events:** shed hours, off hours, trips in the last 1, 3 and 7 days, blocks since the last trip,
  lowest voltage.
- **Weather forecast:** temperature, humidity, wind, rain and cloud for the target day, plus the
  change from the history days.
- **Calendar:** weekday, month, holiday, Ramadan.
- **Feeder:** category, station, critical flag, capacity, age, losses, priority weight.

---

## 5. Validation

| Fold | Target days | Training days |
|---|---|---|
| A | Jul–Oct 2025 (same season as the test) | All other days, 7-day gap |
| B | May–Jun 2026 | Only days before 23 Apr 2026 (pure forward) |

- A change is kept only if it is better on **both** folds.
- **Backtest (`src/backtest.py`):** 4 hidden cases × 10 windows cut from the raw training data in
  the exact test layout (UTC meter rows, kW periods, duplicates, noisy weather). Models are trained
  without the case's period, and each case runs the full pipeline as a new folder.
- **Local scoreboard (`src/local_scoreboard.py`):** turns backtest metrics into points. Best fit:
  A ≈ 15 × AUC, B ≈ 15 × R², C ≈ 30 × saving vs shed-nothing. Used only to compare our own versions.

---

## 6. Task B — hourly demand (`src/train_b.py`)

**Model:** average of two LightGBM regressors.
- `raw`: predicts MW directly (886 trees).
- `relative`: predicts demand ÷ the 7-day level, then multiplies back (1,489 trees).
- 51 features, including the feeder id as a category.
- Fallback for a feeder with no usable history: its typical month × hour demand.

**Hyperparameters (both members):**

| Parameter | Value |
|---|---|
| learning rate | 0.05 |
| num_leaves | 63 |
| min_data_in_leaf | 100 |
| feature_fraction / bagging_fraction | 0.8 / 0.8 |
| lambda_l2 | 1.0 |
| trees | early stopping on the folds × 1.1 |

**Scores (RMSE in MW, lower is better):**

| Model | Fold A | Fold B |
|---|---|---|
| Baseline: same hour 7 days ago | 0.725 | 0.968 |
| LightGBM raw | 0.345 | 0.438 |
| LightGBM relative | 0.344 | 0.440 |
| **Final: raw + relative average** | **0.341** | **0.431** |
| XGBoost (depth 8) | 0.348 | 0.440 |
| Ridge regression | 0.630 | 0.781 |

- R² on the folds: 0.960 / 0.946. Error is about 52–55% lower than the baseline.
- Backtest: RMSE 0.405 MW on measured hours, 0.545 on all hours, R² 0.915.
- Hyperparameter search: 8 other LightGBM settings, none better on both folds. Adding 20% XGBoost
  gained only 0.001 MW, which is not worth a third model type.
- Top features: 7-day same-hour mean, same hour 7 days ago, 7-day max, weekday, feeder, holiday.

---

## 7. Task A — trip risk (`src/train_a_hourly.py`)

**Final model: hour-level LightGBM, 3 seeds (42, 7, 2024).**
- Predicts the chance that a trip starts in each hour of the target day.
- Block probability = 1 − ∏(1 − p_hour) over the block's 6 hours.
- 39 features per hour: that hour's forecast load ÷ capacity (from Task B), that hour's weather,
  the block's trip history, and smoothed long-run trip rates per feeder and per feeder × block
  (from training days only).
- `trip_flag = 1` if `trip_prob ≥ 0.145`. The cut-off is the best F1 on both folds pooled.

**Hyperparameters:**

| Parameter | Value |
|---|---|
| learning rate | 0.03 |
| num_leaves | 15 |
| min_data_in_leaf | 400 |
| feature_fraction / bagging_fraction | 0.8 / 0.8 |
| lambda_l2 | 5.0 |
| seeds | 42, 7, 2024 (average) |

**Scores (ROC-AUC, higher is better):**

| Model | Fold A | Fold B |
|---|---|---|
| Baseline: trips in last 7 days | 0.685 | 0.700 |
| Baseline: complaints | 0.613 | 0.620 |
| Logistic regression | 0.757 | 0.789 |
| XGBoost (depth 3) | 0.770 | 0.806 |
| Block-level LightGBM (Submissions #1–#3) | 0.770 | 0.805 |
| **Final: hour-level LightGBM** | **0.772** | **0.808** |

- At the cut-off 0.145: F1 0.288 / 0.393, precision 0.26 / 0.33, recall 0.33 / 0.49 (fold A / B).
- Honest cut-off check (choose on one fold, score on the other): F1 0.366 and 0.279.
- Backtest: AUC 0.782, F1 0.300 (block model of Submission #2: 0.776, 0.309).

**Tried and rejected (not better on both folds):**
- `scale_pos_weight` for class balance: 0.763 / 0.800.
- `complaints_prev`: no gain, because yesterday's trips carry the same signal.
- 30-setting random search on the block model: 0.771 / 0.810 on the folds, but backtest F1 was worse
  in 4 of 4 cases.
- Blends with XGBoost or logistic regression: no clear gain.
- Feeder × month trip rate: 0.752 / 0.792 (overfits). Interaction features: 0.769 / 0.807.
- Target-day station shedding: no gain, and training has no supply file to build it the same way.
- One hourly model per trip cause: 0.769 / 0.810.

---

## 8. Task C — shedding plan

**Step 1: greedy planner (`src/planner.py`).**
- Works hour by hour per station.
- Draw of each feeder = forecast × pick-up factor if it was off just before.
- Tries every on/off combination of the non-critical feeders (at most 2^8 = 256) and keeps the
  cheapest one that fits under `available_mw / (1 + margin)`.
- Cost of a combination = forecast × priority weight, +15 for a 3rd hour off in a row, +15 past
  6 hours a day, + spread × hours already off today.
- Critical feeders are never shed.
- Settings chosen on validation: margin 8%, spread 2.0.

**Step 2: risk-aware choice (`src/planner_risk.py`), used in the final submission.**
- Builds candidate plans with the greedy planner at margins 0–20% and spread 0 or 2.
- Builds 40 demand scenarios: forecast + the Task B forecast errors of one whole past day for the
  same feeders and hours, scaled by 1.3. Whole days keep the real links between feeders and hours.
- Replays every candidate on every scenario with the 6 rules and keeps the lowest mean cost.

**Replay simulator (`src/replay.py`), the 6 rules:**
1. An off hour costs demand × priority weight.
2. If the feeders left on draw more than the available supply, every feeder on the station loses
   the hour.
3. The first hour back after k hours off draws demand × (1 + 0.12k), k up to 3.
4. Shedding a critical feeder is ignored and costs 30 per hour.
5. Past 6 shed hours in a day: 15 per extra hour.
6. Past 2 shed hours in a row: 15 per extra hour.

**Validation setup:** 920 station-days from both folds, with the Task B out-of-fold forecast,
true demand rebuilt from the meter, and supply as tight as the test supply (median 0.95 of the
forecast). Scenarios for a day use only errors from days more than 7 days away.

**Scores (replay cost, lower is better):**

| Plan | Fold A | Fold B | Total |
|---|---|---|---|
| Shed nothing | – | – | 943,731 |
| Greedy, margin 8%, no spread | – | – | 276,435 |
| Greedy, margin 8%, spread 2.0 | 166,035 | 101,128 | 267,163 |
| Risk-aware, error scale 1.0 | 161,234 | 99,163 | 260,398 |
| **Risk-aware, error scale 1.3 (final)** | **162,382** | **96,699** | **259,081** |
| Risk-aware, error scale 1.6 | 163,632 | 97,569 | 261,201 |
| Plan made with the true demand (lower bound) | – | – | 122,266 |

- The final plan costs 73% less than shedding nothing on validation.
- Backtest: better than the greedy plan in all 4 cases. Saving vs shed-nothing is 0.730 vs 0.717.
- Not used: local search (flipping single feeder-hours). It scored 256,101 on validation but was
  not checked on the backtest in time.

---

## 9. Results summary

| Task | Metric | Validation (fold A / B) | Backtest (4 cases) |
|---|---|---|---|
| A | ROC-AUC | 0.772 / 0.808 | 0.782 |
| B | RMSE (MW) | 0.341 / 0.431 | 0.405 measured, 0.545 all hours |
| B | R² | 0.960 / 0.946 | 0.915 |
| C | Cost vs shed-nothing | −73% | −73% |

**Public scoreboard (5 of 15 windows):**

| Submission | A | B | C | Total | Change |
|---|---|---|---|---|---|
| #1 | 11.56 | 13.30 | 22.62 | 47.48 | First version |
| #2 | 11.55 | 13.40 | 22.47 | 47.42 | B blend, A trip features, C spread |
| #3 | 11.55 | 13.40 | 22.58 | 47.53 | Risk-aware C planner |
| #4 (final) | 11.78 | 13.40 | 22.58 | 47.76 | Hour-level A model |

These points were recorded only. No choice was made from them.

---

## 10. Model size and run time

| Part | Files | Size |
|---|---|---|
| Task B | `task_b_raw.txt` 5.27 MB, `task_b_relative.txt` 9.03 MB | 14.30 MB |
| Task A | 3 hourly models + 3 block models (about 0.34 MB each) | 2.07 MB |
| Task C | `task_c_resid.parquet` (error pool) + `task_c.json` | 2.43 MB |
| Other | feeder profile, trip rates, feeder and calendar copies | 0.08 MB |
| **Total** | | **18.9 MB** |

- Full test run, raw folder to 3 CSVs: **23.7 s** on a laptop CPU (27.8 s with Python start-up).
- Training: cleaning about 10 s, features 5 s, Task B about 6 min (with validation and
  out-of-fold predictions), Task A a few minutes, Task C settings about 3 min.

---

## 11. The app (`frontend/app.py`, `frontend/ui.py`)

Run: `python -m streamlit run frontend/app.py`. Add `?run=1` to the URL to run on open.
`FEEDER24_MODELS=<folder>` runs another set of saved models.

The main element is a board of lit windows: one row per feeder, one cell per hour. A lit cell has power,
a dark cell is switched off by the plan, a half-orange cell is the first hour back (extra load).

**Start page:** folder path, model set (Submission #4 or version 5) and a "Run the plan" button. The folder is checked first, and the message says
which file or column is wrong.

**Header:** day, input folder, download of the 3 CSVs (same files as `src/predict.py`), light or dark.

**Day plan:** one sentence with the worst shortage, the board for all 40 feeders with the shortage in MW
per station and hour, the hours most likely to overload, and the 10 feeder-blocks most likely to trip.

**One station:** demand, supply and load after the plan, then the chance of overload, the shedding plan and
the trip risk. All of them share one hour axis. Below: a table of the station's feeders.

**Model checks:** validation error, trip ranking, plan cost by safety margin with the planner in use, and
the top features of the models in use. Numbers come from `models/*.json` and the model files. Only the two
Task A baselines are typed in (from `src/check_features.py`).

**Chance of overload (`planner_risk.plan_outlook`):** replays the finished plan on 200 past error days. It
does not change the plan. With Submission #4 it predicted 158 overload hours on the 4 backtest cases and 216
happened (original answers); most of the gap is in May and June. Version 5: 69 predicted, 96 happened
(corrected demand). Read it as a guide to the risky hours, not as an exact number.

**Plots**
- App charts are drawn with matplotlib in the project style (`src/plot_style.py`: serif font,
  bold labels, dashed grid) and embedded as SVG.
- Cleaning plots in `dataset/processed/plots/`:
  - `01_kw_fix_F04.png`: a feeder's kW period before and after the fix.
  - `02_status_week_F30.png`: one week of a feeder with each hour's status (ok, off, partial, pick-up, …).
  - `03_rearrangement_F12_F40.png`: F12 load before and after the split into F12 + F40.
  - `04_pickup.png`: measured pick-up factor by hours off, against rule 3.
