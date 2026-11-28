# Session notes — FEEDER-24 (Technoverse 5.0, 28 Nov 2026, deadline 6:00 PM)

## Done
- Read the PDF. COMPETITION_INFO.md (rules + data), PLAN.md (architecture), CLAUDE.md (project rules).
- Data moved to dataset/raw. Cleaning done: src/clean.py -> dataset/processed (about 10 s).
- dataset/DATA_CLEANING.md explains every step. MODEL_CARD.md started (data prep section).

## Key cleaning facts
- Task B target = `demand` (ok hours only, 370k). History features = `load_filled`.
- Task A feature = `complaints_prev` (leak-free). Never use `complaints_24h_leaky` or trip `cause`.
- Pick-up in data matches rule 3 exactly (1.12 / 1.24 / 1.36).
- F12 split into F12 + F40 on 2026-02-01.
- clean_folder(split_dir, feeders) works on any test-style folder (for the app).

- Step 1 done (13:50-14:10): src/features.py -> dataset/processed/features/{train,test}_{a,b}.parquet.
  Folds in features.FOLDS / fold_masks(). Checks + baselines: src/check_features.py.
  Baselines B RMSE: lag7 0.725 (fold A) / 0.968 (fold B). A AUC: trips7 0.685 / 0.700.

- Step 2 done: models/task_b.txt (raw MW + feeder id). RMSE 0.346 / 0.438 vs baseline 0.725 / 0.968.
  OOF preds: dataset/processed/features/train_b_oof.parquet.
- Step 3 done: models/task_a.txt + task_a_rates.parquet + meta (cut-off 0.145). AUC 0.765 / 0.800. No complaints.
- Replay simulator src/replay.py + tests/test_replay.py (all pass).

- Step 4 done (14:25): src/planner.py, src/tune_c.py (margin 0.08), src/predict.py (folder -> 3 CSVs, 21 s).
  outputs/submission_{a,b,c}.csv ready = submission #1. tests/check_submission.py all pass.

## Left to do
- User submits #1. Then improvement round (B blend, A features + seeds; keep only if both folds improve).
- Possible C gain: day-level look-ahead (daily-limit penalties are 24% of plan cost).
- Streamlit app, MODEL_CARD.md, submissions (max 6).

## Decisions
- Solo. Stack: pandas + LightGBM + greedy shedding planner + Streamlit.
- Outliers (> 1.5 x capacity, 10 rows) excluded to be safe.
- App design: design/APP_DESIGN.md + design/app_mockup.html (light/dark, tabs Overview/Forecast/Trip risk/Plan/Model performance). Not built in Streamlit yet.
