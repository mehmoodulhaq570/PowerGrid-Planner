# PowerGrid Planner

Day-ahead demand forecast, trip risk and load-shedding plan for a power distribution network.
Solo entry for the FEEDER-24 challenge, Technoverse 5.0 Machine Learning track (ACM CUI), 28 November 2026.

The main version is **version 5**, improved after the competition and never submitted. The version that was
submitted and ranked is **Submission #4**, kept in `submissions/sub4/`.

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

**Task B: demand.** A formula per feeder: daily shape, cooling and humidity, day type, holidays and rooftop solar
that grows over time. The last 7 days set today's level. Hours just after an outage are corrected for the restart
surge instead of thrown away. A few small trees correct what is left.

**Task A: trip risk.** A small hazard model (about 50 numbers) gives the chance of a trip in each hour from load ÷
capacity, wind, rain, heat, the feeder itself, and whether it tripped in the last 48 hours. The block chance combines
its 6 hours. `trip_flag` uses a cut-off of 0.18, chosen on our own validation.

**Task C: shedding.** The planner searches the whole day at once. It finds the best 24-hour schedule for one or two
feeders exactly, with the others fixed, and repeats until the cost stops falling. Every plan is judged on about 480
past days of forecast errors with the 6 replay rules, so the safety reserve follows from the data.

**Honest validation.** Two folds: Jul–Oct 2025 (same season as the test) and May–Jun 2026 (pure
forward in time). A change is kept only if it is better on **both** folds. A backtest of 4 hidden
cases × 10 windows is cut from the raw data in the exact test layout and run end to end. We
recorded scoreboard points but never chose anything from them.

---

## 3. Results

**Version 5 (main) against Submission #4**

| Task | Check | Baseline | Submission #4 | Version 5 |
|---|---|---|---|---|
| A | ROC-AUC, two validation periods | 0.685 / 0.700 (trips last 7 days) | 0.772 / 0.808 | **0.779 / 0.821** |
| A | Backtest F1 (4 cases) | – | 0.300 | **0.329** |
| B | RMSE (MW), two validation periods | 0.725 / 0.968 (same hour last week) | 0.341 / 0.431 | **0.307 / 0.367** |
| B | R², two validation periods | – | 0.960 / 0.946 | **0.968 / 0.962** |
| C | Backtest cost, corrected demand | – | 12,579 | **9,262** |
| C | Backtest cost, original answers | 55,375 (shed nothing) | 14,902 | **14,278** |

Limits and method: [experiments/v5/RESULT.md](experiments/v5/RESULT.md). Version 5 was never scored on the public
or private board.

**Public scoreboard (5 of 15 windows)**

| Submission | A | B | C | Total | What changed |
|---|---|---|---|---|---|
| #1 | 11.56 | 13.30 | 22.62 | 47.48 | First full pipeline |
| #2 | 11.55 | 13.40 | 22.47 | 47.42 | Task B blend, new trip features, shed spread |
| #3 | 11.55 | 13.40 | 22.58 | 47.53 | Risk-aware Task C planner |
| **#4 (final)** | **11.78** | **13.40** | **22.58** | **47.76** | Hour-level Task A model |

Points are out of 15 (A), 15 (B) and 25 (C), 55 in total. Submission #4 was 9th on the public board.
The best total was 49.21; the best single scores on the first page were A 13.02, B 13.67 and C 23.19.
The final rank uses the private 10 windows plus the judges' assessment.

**Size and speed:** 4.9 MB of saved models. A full test run from the raw folder to 3 CSVs takes about 60 s on one
CPU core, most of it for the planner (Submission #4: 18.9 MB, about 20 s).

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
and gives the same 3 CSVs as `predict.py`. Under **Models** you can switch to Submission #4.

![Day plan: every feeder and hour on one board](docs/images/app_overview.png)

![One station: demand, plan and risk on one hour axis](docs/images/app_shedding_plan.png)

Both screenshots are from a real run on `dataset/raw/test` (version 5, window 0).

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
├── models/           saved models used by predict.py and the app (= version 5)
├── outputs/          CSVs of version 5 for dataset/raw/test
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

**Saved models (version 5)**

| Task | Model | Files in `models/` |
|---|---|---|
| A | Hazard model, cut-off 0.18 | `task_a_hazard.json`, `task_a_meta.json` |
| B | Demand formula + small correction trees | `normal_model.npz`, `correction.npz`, `meta.json`, `task_b_meta.json`, `feeder_profile.parquet` |
| C | Whole-day planner, past errors × 1.1 | `task_c.json`, `task_c_resid.parquet` |

---

## 6. Retrain

Version 5 (writes to `models/`). `torch` and `catboost` are needed for training only.

```bash
pip install torch catboost
python src/clean.py
python src/features.py
python experiments/b_boost/train_b2.py
python experiments/b_boost/train_b2.py --folds
python experiments/b_boost/train_b2.py --oof
python experiments/v5/truth.py
python experiments/v5/build.py final heldout backtest
```

Submission #4 (writes to `experiments/sub4_retrain/models/`, never to `models/`):

```bash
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
