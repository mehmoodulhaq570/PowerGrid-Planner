# PowerGrid Planner

Day-ahead demand forecast, trip risk and load-shedding plan for a power distribution network.
Solo entry for the FEEDER-24 challenge, Technoverse 5.0 Machine Learning track (ACM CUI), 28 November 2026.

**Contents:** [Problem](#1-problem) · [Our approach](#2-our-approach) · [Results](#3-results) ·
[Quick start](#4-quick-start) · [Repository layout](#5-repository-layout) · [Retrain](#6-retrain) ·
[Documentation](#7-documentation)

---

## 1. Problem

A made-up utility, the Lahore Distribution Company, runs **40 feeders** from **5 grid stations**.
Each station gets a limited amount of power per hour. Every evening the control room plans the
next day by hand. The task is to build a tool that does this from data.

The test set has 15 windows. Each window gives 7 days of history and asks about 1 target day.

| Task | Question | Output | Scored by |
|---|---|---|---|
| **A**: trip risk | Will an unplanned trip start on a feeder in each 6-hour block? | `submission_a.csv`: `trip_prob`, `trip_flag` (2,400 rows) | ROC-AUC + F1 |
| **B**: demand forecast | How much power would each feeder draw each hour if it stayed on? | `submission_b.csv`: `demand_mw` (14,400 rows) | RMSE (MW), R² |
| **C**: shedding plan | Which feeders should be switched off each hour to stay within station supply? | `submission_c.csv`: `shed` (14,400 rows) | Replay cost under 6 rules |

Task C plans are replayed against the real demand. An off hour costs demand × priority weight.
If a station is overloaded, every feeder on it loses the hour. A feeder coming back draws up to
36% extra in its first hour. Shedding a critical feeder, more than 6 hours a day, or more than
2 hours in a row costs extra.

The data is messy on purpose: UTC timestamps, meters in kW instead of MW, duplicates, stuck
meters, a feeder split, a hand-typed shedding log and a complaints column that leaks the answer.

Rules: no external data, every submitted number comes from code, at most 6 submissions, and a
working app that runs the saved models on any test-style folder.
Full details: [docs/COMPETITION_INFO.md](docs/COMPETITION_INFO.md).

---

## 2. Our approach

```
test folder ──> clean.py ──> features.py ──> Task B model ──> demand forecast ──┬──> submission_b.csv
(raw CSVs)      (fix data)    (7-day history                                     │
                               → target day)                                     ├──> Task A model ──> submission_a.csv
                                                                                 │    (uses the forecast)
                               station_supply.csv ───────────────────────────────┴──> Task C planner ──> submission_c.csv
                                                                                      (uses the forecast)
```

**Clean first.** One cleaning function handles both training data and any test folder. It fixes
time zones, units and duplicates. It marks off, partial, pick-up, stuck and outlier hours so they
are never used as demand. 370,409 hours (81%) are trusted demand targets. The pick-up measured
in the data (× 1.118 / 1.234 / 1.365) matches the replay rule. See
[dataset/DATA_CLEANING.md](dataset/DATA_CLEANING.md).

**Train the way we test.** Every training example copies the test layout: 7 days of history and
1 target day, as a sliding window over the training period. The same feature code builds train
and test.

**Task B: demand.** An average of two LightGBM models: one predicts MW directly, the other predicts
demand relative to the feeder's 7-day level. Features: same-hour history, lags, trend, weather
forecast, calendar and feeder data.

**Task A: trip risk.** A LightGBM model predicts the chance of a trip in each **hour**, using that
hour's forecast load ÷ capacity from Task B, its weather and the feeder's trip history (3 seeds,
averaged). The block chance is 1 − ∏(1 − p_hour) over the block's 6 hours. `trip_flag` uses a
cut-off of 0.145, chosen on our own validation.

**Task C: shedding.** A greedy planner checks every on/off combination of the non-critical
feeders at each station and hour. It keeps the cheapest one that fits under supply with a
safety margin. A risk-aware step then builds candidate plans at several margins and replays each
one on 40 demand scenarios (forecast + real past forecast errors × 1.3). It keeps the plan with the
lowest mean cost. The replay simulator implements all 6 rules and is unit-tested.

**Honest validation.** Two folds: Jul–Oct 2025 (same season as the test) and May–Jun 2026 (pure
forward in time). A change is kept only if it is better on **both** folds. A backtest of 4 hidden
cases × 10 windows is cut from the raw data in the exact test layout and run end to end. We
recorded scoreboard points but never chose anything from them.

---

## 3. Results

**Validation (fold A / fold B) and backtest**

| Task | Metric | Baseline | Final model | Backtest (4 cases) |
|---|---|---|---|---|
| A | ROC-AUC | 0.685 / 0.700 (trips last 7 days) | **0.772 / 0.808** | 0.782 |
| B | RMSE (MW) | 0.725 / 0.968 (same hour last week) | **0.341 / 0.431** | 0.405 (measured hours) |
| B | R² | – | **0.960 / 0.946** | 0.915 |
| C | Replay cost | 943,731 (shed nothing) | **259,081** (−73%) | −73% vs shed nothing |

**Public scoreboard (5 of 15 windows)**

| Submission | A | B | C | Total | What changed |
|---|---|---|---|---|---|
| #1 | 11.56 | 13.30 | 22.62 | 47.48 | First full pipeline |
| #2 | 11.55 | 13.40 | 22.47 | 47.42 | Task B blend, new trip features, shed spread |
| #3 | 11.55 | 13.40 | 22.58 | 47.53 | Risk-aware Task C planner |
| **#4 (final)** | – | – | – | – | Hour-level Task A model |

Best public points per task at the time of Submission #1: A 12.25, B 13.50, C 23.03.
The final rank uses the private 10 windows plus the judges' assessment.

**After the competition: version 5** (`experiments/v5/`, not submitted)

| Task | Check | Submission #4 | Version 5 |
|---|---|---|---|
| A | ROC-AUC, two validation periods | 0.772 / 0.808 | **0.779 / 0.821** |
| B | RMSE (MW), two validation periods | 0.341 / 0.431 | **0.307 / 0.367** |
| C | Backtest cost, corrected demand | 12,579 | **9,262** |
| C | Backtest cost, original answers | 14,902 | **14,278** |

A demand formula (daily shape, weather, day type, rooftop solar), a small trip hazard model and a planner that
searches the whole day. Details and limits: [experiments/v5/RESULT.md](experiments/v5/RESULT.md).
Pick it in the app under **Models**, or run
`python src/predict.py dataset/raw/test <out_folder> experiments/v5/models`.

**Size and speed (Submission #4):** 18.9 MB of saved models. A full test run from the raw folder to 3 CSVs takes
about 24 s on a laptop CPU.

---

## 4. Quick start

Tested with Python 3.14.0. Run every command from the project root.

```bash
pip install -r requirements.txt
```

**Predict** on any test-style folder (writes the 3 CSVs):

```bash
python src/predict.py dataset/raw/test outputs
```

**App** (Streamlit control room: day plan for all feeders, one station in detail, model checks):

```bash
python -m streamlit run frontend/app.py
```

Enter the test folder and press **Run the plan**, or open
`http://localhost:8501/?run=1` to run on open. The app only uses the saved models in `models/`
and gives the same 3 CSVs as `predict.py`.

![Day plan: every feeder and hour on one board](docs/images/app_overview.png)

![One station: demand, plan and risk on one hour axis](docs/images/app_shedding_plan.png)

Both screenshots are from a real run on `dataset/raw/test` (Submission #4 models, window 0).

**Checks:**

```bash
python tests/check_submission.py
python -m pytest -q tests
```

---

## 5. Repository layout

```
├── src/              cleaning, features, training, planners, replay simulator, predict.py
├── frontend/         Streamlit app (app.py page, ui.py styles and charts)
├── models/           saved models used by predict.py and the app (= Submission #4)
├── outputs/          CSVs from the last predict.py run
├── submissions/      models/ and outputs/ of each submission (sub1 … sub4)
├── dataset/          raw data (read-only), cleaned data, DATA_CLEANING.md
├── tests/            submission format, replay rules, unusual input folders, app
├── backtest/         4 backtest cases, models per period, results/
├── results/          model search and tuning logs
├── experiments/      ideas that were tried, each with a RESULT.md
├── docs/             competition info, plan, system description, app design
├── MODEL_CARD.md     data prep, validation, models, cut-off, safety margin, size, run time
└── requirements.txt
```

**Saved models (Submission #4)**

| Task | Model | Files in `models/` |
|---|---|---|
| A | Hour-level LightGBM, 3 seeds, cut-off 0.145 | `task_a_hourly_yh_s*.txt`, `task_a_s*.txt`, `task_a_meta.json`, `task_a_rates.parquet` |
| B | LightGBM blend: raw-MW model + relative model | `task_b_raw.txt`, `task_b_relative.txt`, `task_b_meta.json` |
| C | Risk-aware planner, 40 error scenarios × 1.3, margin 0.08 | `task_c.json`, `task_c_resid.parquet` |

---

## 6. Retrain

```bash
python src/clean.py
python src/features.py
python src/train_b.py
python src/train_a.py
python src/train_a_hourly.py
python src/tune_c.py
python src/tune_c_risk.py 40 --no-local --scale=1.3 --save
```

---

## 7. Documentation

| File | Content |
|---|---|
| [MODEL_CARD.md](MODEL_CARD.md) | Model card required by the competition |
| [docs/SYSTEM_DESCRIPTION.md](docs/SYSTEM_DESCRIPTION.md) | Full system: cleaning, features, each task, scores, app |
| [docs/COMPETITION_INFO.md](docs/COMPETITION_INFO.md) | Rules, tasks, scoring, dataset and data problems |
| [dataset/DATA_CLEANING.md](dataset/DATA_CLEANING.md) | Every cleaning step and why |
| [docs/PLAN.md](docs/PLAN.md) | Original plan and time table |
