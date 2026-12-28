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
  Submission #2 in outputs/ (backup outputs_sub2/). v1 backup: models_sub1/ (was models_v1/), outputs_sub1/.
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

- Sub #3 work (16:00-16:25): A tuned params (train_a PARAMS, cut-off 0.130), backtest A +0.03 pts.
  A feature "target-day station shedding" rejected (no gain). C risk planner src/planner_risk.py
  (candidate greedy plans + local search, scored on 40 error scenarios from models/task_c_resid.parquet),
  validated by src/tune_c_risk.py: -2.5% cost no-local, both folds. Backtest C +0.10 pts (2/4 cases).
  task_c.json planner="risk" (fallback greedy if key missing). Backups: models_sub2/, outputs_sub2/.

- Task A shedding-feature idea checked (16:35), DROPPED: trip rate vs same-day shed hours in block
  0h 5.3%, 1h 4.5%, 2h 5.9%, 3h 6.5%, 4h+ 8.7% (n=710); days with no shedding have MORE trips (6.9%).
  Weak signal, and test has no target-day shedding (only our plan), so train/test would not match.
- Sub #3 candidate (tuned A + risk-aware C) NOT submitted: A F1 worse 4/4 cases, C worse in May-Jun.

- 16:50: hybrid (tuned A + greedy C) built in experiments/sub3_hybrid/ -> about equal to sub2, not submitted.
  Other session's candidate saved in experiments/sub3_candidate/. models/ + outputs/ restored to sub #2
  (pipeline rerun = identical CSVs). MODEL_CARD.md updated to describe sub #2 as final.

- 17:10 Task A trip-log features (cause counts, outage hours, station trips 7d, city trips yesterday)
  in experiments/a_cause/: AUC gain +0.0000 / +0.0002 (sub2 0.7702 / 0.8046 reproduced). No real gain. Dropped.

- 16:48: risk C with errors x1.3 fixes the May-Jun case: better in 4/4 backtest cases, -3.0% on
  validation (both folds), local C +0.38 pts. Candidate = Sub #2 A/B + this C in
  experiments/sub3_c_risk/ (RESULT.md). Not in models/ yet: user decides. Tuned A dropped (F1 worse 4/4).

- Sub #3 SUBMITTED (experiments/sub3_c_risk/outputs). Public: A 11.55, B 13.40, C 22.58, total 47.53.
  3 of 6 used. models/ = Sub #3 (A/B from sub2, task_c.json planner risk x1.3 written by
  `src/tune_c_risk.py 40 --no-local --scale=1.3 --save`). outputs/ rebuilt = submitted files.
  App test passes with these models. train_a.py PARAMS back to sub2 values (TUNED_PARAMS kept, unused).
  User reminder: never pick changes from the public board (hidden 10 windows decide).

- 17:15 Task A improvement attempt (experiments/a_improve/RESULT.md): test complaints = honest
  yesterday value (no leak to use); feeder x month rate and interaction features not better on both
  folds. No AUC gain. Task A unchanged. No new submission.

- 17:15 experiments/a_boost/: hour-level Task A model, AUC 0.7717 / 0.8081 vs 0.7702 / 0.8046 (better on
  both folds, about +0.04 points). Outputs ready there (B, C = sub2). Not backtested. See RESULT.md.
- WARNING: another session changed models/task_c.json again at 16:57 (risk planner) and moved app to frontend/.
  models/ is no longer exactly sub #2 for Task C.

- 17:15 Frontend moved to frontend/. Charts now sit inside cards with title, caption and legend, as in design/app_mockup.html. Shed-plan caption names the planner from task_c.json. Headless run + screenshot: no errors.

- 17:26 FINAL PACKAGE: experiments/a_boost/final/ (+ final_package.zip). Hourly Task A + B from sub2 + risk C as
  live sub #3; only A differs from sub #3. CSVs checked (ALL PASSED), app reproduces them. User to submit as #4.

- 17:40 Sub #4 (submitted, from experiments/a_boost/final/, model copies there deleted 17:50, zip kept) is now the main code: hourly Task A (src/train_a_hourly.py, models/task_a_hourly_yh_s*.txt, cut-off 0.145) + Sub #2 B + Sub #3 risk C. src/predict.py and MODEL_CARD.md taken from the package; train_a.py, task_c.json, frontend/ kept from main. predict + app give CSVs byte-identical to Sub #4. Backups: models_sub3/, outputs_sub3/ (Sub #3), models_sub4/, outputs_sub4/ (Sub #4).

- 17:55 Repo tidy: README.md added, outputs_sub3_x13 deleted, models_v1 -> models_sub1, search logs -> results/, __pycache__ untracked + gitignored.

- 2026-11-30 Repo restructure: models_sub1..4 + outputs_sub1..4 -> submissions/subN/{models,outputs}/.
  COMPETITION_INFO.md, PLAN.md, SYSTEM_DESCRIPTION.md, design/, PDF -> docs/ (CLAUDE.md paths updated).
  Backtest CSVs + logs -> backtest/results/ (backtest.py, local_scoreboard.py write/read there).
  experiments/: a_boost/final/ removed (same as final_package.zip); copies identical to src/ removed;
  kept copies fall back to src/ for imports. Checks: predict = Sub #4 byte-identical, tests pass.

- 2026-11-30 Task A ceiling check (scratchpad only, no code change): TRUE target-day load + shedding as
  features gives block AUC 0.776 / 0.812 vs ours 0.772 / 0.808 -> model is near the ceiling.
  Public A uses 5 windows (~45 positives): AUC std 0.049 = ~0.7 points, same size as the gap to the top team.
  Mild mismatch: training uses observed target-day weather, test has a noisier forecast.
  F1 same story: TRUE info gives best F1 0.30 / 0.41 vs ours 0.29 / 0.39; public 5-window F1 std 0.087.
  Cut-off 0.145 is fine (honest cross-fold loss 0.015-0.03). Gap to top team = public noise, not a bug.
- 2026-11-30 README: app screenshots in docs/images/ (overview, shedding plan; light mode, real run).
- 2026-11-30 README rewritten (problem -> approach -> results -> quick start -> layout). Title "PowerGrid Planner".
  GitHub repo renamed PowerGrid-Planner; origin = https://github.com/mehmoodulhaq570/PowerGrid-Planner.git.
- 2026-11-30 CLAUDE.md updated: project status (competition over), new layout, regression check, Task A findings.
- 2026-12-02 Top solution pitch film (FEEDER24_Pitch_Film_4K30.mp4, untracked, 365 MB) transcribed:
  burned-in captions read with Tesseract -> docs/PITCH_FILM_TRANSCRIPT.md. Their claims are from their own
  validation, not checked. Comparison with ours:
  - Cleaning, leak fix, validation (7d history -> 1 day, 2 forward folds), risk-aware planning: same as ours.
  - Task B: they blend 4 GBM families x 3 seeds + 4 GPU nets (MLP, gated, TCN, FT-Transformer), RMSE 0.74 -> 0.29,
    R2 0.97. Ours: 2 LightGBM, baseline 0.725 -> 0.341 / 0.431, R2 0.960 / 0.946. ~15% lower RMSE = real gap,
    but only ~+0.15 pts (B ~ 15 x R2).
  - Task A: GBM + hourly hazard model, AUC ~0.80. Ours 0.772 / 0.808, both at ceiling. No gap.
  - Task C: exact constraint programming per station-day (surge, 2h, 6h as hard rules), 4 reserves x 200 scenarios.
    Ours: greedy per hour + penalties, ~22 candidates x 40 scenarios. Perfect-demand bound 122k vs ours 259k is
    mostly forecast error; local search only gave 256k (-1.2%). Exact solver likely +1-3% = ~+0.1-0.3 pts.
  - Size/speed: theirs 26 MB, "minutes"; ours 18.9 MB, 23.7 s. We are ahead.
  - Their robustness test: 9 planted data traps; ours: 4 backtest cases (UTC, kW, duplicates, noisy weather).
  - Total gap likely < 0.5 pts, inside public-board noise.

- 2026-12-28 New app (day board, one station, model checks), pipeline fixes for unusual folders, tests/ for both.
- 2026-12-28 Version 5 in experiments/v5/ (trees wt/a-trips, wt/b-demand, wt/c-plan merged): better than Sub #4 on A, B
  and C. src/predict.py picks the engine from the models folder.
  Backtest answers for hours without a reading were wrong by 0.81 MW; use experiments/v5/truth.parquet + score_true.py.
- 2026-12-28 User decided: version 5 is the main version. models/ + outputs/ = version 5, Sub #4 stays in submissions/sub4/.
  Old training scripts write to experiments/sub4_retrain/models/.

## Left to do
- Competition over (deadline was 28 Nov). Final = Sub #4.
- Sub #4 public: A 11.78 /15, B 13.40 /15, C 22.58 /25, total 47.76, rank 9 (best total 49.21). Private rank not known yet.
  C is out of 25, so "30 x saving" in src/local_scoreboard.py is wrong; 25 x share of possible saving is closer.
- Optional (from the pitch film comparison, in experiments/ only, final models stay as they are):
  1. Task C exact solver (OR-Tools CP-SAT per station-day) inside planner_risk. Best value: adds no model size.
  2. Task B neural-net blend (MLP / FT-Transformer). Small gain, costs size and speed; torch here is CPU only.
  3. More planted data traps in the backtest (aim for 9 kinds).
- 2026-12-28: see docs/PLAN.md section 11 (new app, bug fixes, three improvement trees).
- Decide: commit docs/PITCH_FILM_TRANSCRIPT.md? Keep the 365 MB video out of git (add to .gitignore).

## Decisions
- Solo. Stack: pandas + LightGBM + greedy shedding planner + Streamlit.
- Outliers (> 1.5 x capacity, 10 rows) excluded to be safe.
- App design chosen: design/app_mockup.html (full 5-tab version, light/dark). Trimmed 3-tab version rejected (kept as app_mockup_simple.html). Built (15:40), moved to frontend/ (17:15): frontend/app.py + frontend/ui.py, run `python -m streamlit run frontend/app.py` from the project root (.streamlit/config.toml stays in the root) (plain `streamlit` uses a Python without lightgbm). `?run=1` runs on open. Charts are embedded PNGs (plot_style), model numbers read from models/*.json.

- 17:05 A tries (folder experiments/a_plus deleted after) vs Sub #2 on both folds. Best = rank blend with logistic, +0.001 AUC
  (about +0.02 pts). Weather rates and logistic alone worse. Top-share flag rule +0.01-0.02 F1 cross-fold. No resubmit. Blend on backtest: 2 of 4 cases better, mean 0.000.
