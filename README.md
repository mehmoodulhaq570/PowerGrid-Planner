# FEEDER-24

Demand forecast, trip risk and load-shedding plan for 40 feeders on 5 grid stations.
Final submission: Submission #4. Details in `MODEL_CARD.md`.

## Run

Python with pandas, numpy, lightgbm, scikit-learn, scipy, matplotlib and streamlit.
Run every command from the project root.

Predict (any test-style folder, writes the 3 CSVs):

```
python src/predict.py dataset/raw/test outputs
```

App:

```
python -m streamlit run frontend/app.py
```

Pick the test folder in the sidebar and press **Run models**, or open
`http://localhost:8501/?run=1` to run on open. The app uses the saved models only.
It gives the same 3 CSVs as `predict.py`.

Checks:

```
python tests/check_submission.py
python -m pytest -q tests/test_replay.py
```

## Models (Submission #4)

| Task | Model | Files in `models/` |
|---|---|---|
| A trip risk | Hour-level LightGBM, 3 seeds, block probability from the 6 hours, cut-off 0.145 | `task_a_hourly_yh_s*.txt`, `task_a_s*.txt`, `task_a_meta.json`, `task_a_rates.parquet` |
| B demand | LightGBM blend of a raw-MW model and a relative model | `task_b_raw.txt`, `task_b_relative.txt`, `task_b_meta.json` |
| C shedding | Risk-aware planner on 40 past-error scenarios, errors x1.3, safety margin 0.08 | `task_c.json`, `task_c_resid.parquet` |

## Folders

| Path | What |
|---|---|
| `src/` | Cleaning, features, training, planners, replay, `predict.py` |
| `frontend/` | Streamlit app (`app.py` page, `ui.py` styles and charts) |
| `models/` | Saved models used by `predict.py` and the app (= Submission #4) |
| `outputs/` | CSVs from the last `predict.py` run |
| `submissions/sub1..4/` | `models/` and `outputs/` of each submission |
| `dataset/` | Raw data (read-only) and cleaned data from `python src/clean.py`; see `dataset/DATA_CLEANING.md` |
| `tests/` | Submission format checks and replay tests |
| `backtest/` | 4 backtest cases, models per period, `results/` (backtest and local scoreboard CSVs) |
| `results/` | Model search and tuning logs |
| `experiments/` | Ideas that were tried: `RESULT.md`, logs and the scripts that differ from `src/` (shared code is read from `src/`) |
| `docs/` | `COMPETITION_INFO.md` (rules, data facts), `PLAN.md` (approach), `SYSTEM_DESCRIPTION.md`, `design/` (app mockup) |

## Retrain

```
python src/clean.py
python src/features.py
python src/train_b.py
python src/train_a.py
python src/train_a_hourly.py
python src/tune_c.py
python src/tune_c_risk.py 40 --no-local --scale=1.3 --save
```
