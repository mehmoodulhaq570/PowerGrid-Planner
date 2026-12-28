# PowerGrid Planner (FEEDER-24) project rules

Competition project, solo. Development ended 6:00 PM, 28 Nov 2026. Final = Submission #4 (4 of 6 used).
GitHub repo: `PowerGrid-Planner`. The main version is now version 5 (28 Dec 2026, after the competition, never submitted).

## Source of truth
- `docs/COMPETITION_INFO.md`: rules, tasks, scoring, dataset facts and data problems (from the PDF and our checks).
- `docs/PLAN.md`: our original approach and time plan. `docs/SYSTEM_DESCRIPTION.md`: the final system in full.
- Before any key decision (cleaning, features, validation, model choice, cut-off, safety margin, submission, app design), check it against these files.
- If a decision breaks a rule in `docs/COMPETITION_INFO.md`, stop and tell me.
- If a decision changes the plan, update `docs/PLAN.md` and note it in `.claude/session.md`.

## Hard rules (from the PDF)
- No external data.
- Never tune on the scoreboard. Choose the cut-off and the safety margin on our own validation.
- Every submitted number must come from code. No hand edits, no hardcoded predictions.
- Max 6 submissions. Submit only when validation improves.
- The app must run saved models on any test-style folder, with no code edits.
- Keep `MODEL_CARD.md` updated as we go.

## Layout
- `src/` stays flat (scripts import each other; the app imports `src`). `frontend/` = Streamlit app.
- `models/` and `outputs/` = version 5, made by `experiments/v5/build.py final` and `predict.py`. Don't overwrite them otherwise. Submission #4 (competition final) = `submissions/sub4/`, never change it. Put new tries in `experiments/<name>/` with a `RESULT.md`.
- `submissions/subN/{models,outputs}/` = backups of each submission.
- `backtest/` = 4 cases + per-period models; result CSVs go to `backtest/results/`.
- Experiment scripts keep only files that differ from `src/` and read the rest from `src/`.
- README screenshots: `docs/images/`. Capture them from a real app run on `dataset/raw/test`, light mode, under 300 KB each.

## Working
- Raw data in `dataset/raw/` is read-only. Cleaned data is in `dataset/processed/` (made by `python src/clean.py`).
- `dataset/DATA_CLEANING.md` explains every cleaning step. Use `demand` as the Task B target and `complaints_prev` (never `complaints_24h_leaky`) for Task A.
- Prefer small, fast models (size and speed are judged).
- All plots use `src/plot_style.py` (`style()` and `save()`), copied from the user's Solar FYP project style: serif font, bold titles and labels, dashed grid, 300 dpi.
- `src/predict.py` picks the engine from the models folder it is given (third argument).
- After a change, check that `python src/predict.py dataset/raw/test <dir>` still matches `outputs/` byte for byte, and with `submissions/sub4/models` as third argument `submissions/sub4/outputs/` (one `trip_prob` may differ by 1e-16 between machines). Then run `tests/check_submission.py` and `pytest tests`.
- Score Task C with `experiments/v5/score_true.py`: the original backtest answers are wrong in hours without a meter reading.

## Known findings
- Task A has little left to gain. The old block model reached only AUC 0.776 / 0.812 even with the true target-day load and shedding; version 5 is at 0.779 / 0.821 (F1 0.295 / 0.422) thanks to the 48-hour trip effect and the better forecast.
- The public board (5 windows, about 45 trips) has noise of ±0.05 AUC and ±0.09 F1. Don't chase public Task A points.
