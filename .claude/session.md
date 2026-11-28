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

- Improvement round done (15:05): B blend raw+relative (0.341/0.431), A new trip feats + 3 seeds
  (AUC 0.770/0.805, cut-off 0.135, honest F1 0.28-0.37, spw rejected), C margin 0.08 + spread 2.0 (267k vs 276k).
  Submission #2 in outputs/ (backup outputs_sub2/). v1 backup: models_v1/, outputs_sub1/.
- Backtest harness: src/make_backtest.py, src/evaluate.py, src/backtest.py (4 cases x 10 windows,
  held-out models per period) -> backtest/backtest_results.csv.

- Backtest done (15:12): A AUC 0.776 F1 0.31, B RMSE 0.545 all / 0.405 measured, C -72% vs no-shed.
  Found + fixed: no-history feeder -> 0 MW (fallback models/feeder_profile.parquet). Sub #2 unchanged.

- Sub #2 submitted by user (~15:20). Sub #1 public points: A 11.56, B 13.30, C 22.62 (top: 12.25, 13.50, 23.03).
- Underfit check (src/check_fit.py): NOT underfit. Bigger A/B models give worse validation on both folds.
- Local scoreboard (src/local_scoreboard.py): best-fit formulas A = 15 x AUC (off 0.02),
  B = 15 x R2 (off 0.40), C = 30 x saving vs no-shed (off 1.41). Predicts sub2 +0.10 / +0.03 / +0.30.
  Verify against the real sub2 points when they arrive.

- App check (15:45): headless AppTest run, no errors, 5 tabs, CSVs identical to outputs/ (Sub #2).
- Model search running (src/model_search.py a / b -> results/). Rule: keep only if better on BOTH folds.

- Sub #2 real public points: A 11.55, B 13.40, C 22.47 (sub1 11.56 / 13.30 / 22.62). Rank 5 -> 6.
  Local scoreboard had predicted +0.10 / +0.03 / +0.30. C is the noisy one (backtest std 0.56, 3/4 cases better).
- Model search done (16:00): only tuned A LightGBM wins clearly (+0.003 AUC). B unchanged. Sub #3 candidate in outputs/.

## Left to do
- MODEL_CARD.md, submissions (max 6). Make final submission from the app.

## Decisions
- Solo. Stack: pandas + LightGBM + greedy shedding planner + Streamlit.
- Outliers (> 1.5 x capacity, 10 rows) excluded to be safe.
- App design chosen: design/app_mockup.html (full 5-tab version, light/dark). Trimmed 3-tab version rejected (kept as app_mockup_simple.html). Built (15:40): app.py + src/ui.py, run `python -m streamlit run app.py` (plain `streamlit` uses a Python without lightgbm). `?run=1` runs on open. Charts are embedded PNGs (plot_style), model numbers read from models/*.json.
