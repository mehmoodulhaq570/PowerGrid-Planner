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

## Left to do
- Features + validation windows (7 days history -> 1 target day, focus Jul-Oct 2025).
- Task B model, Task A model + cut-off, Task C planner + replay simulator.
- Streamlit app, MODEL_CARD.md, submissions (max 6).

## Decisions
- Solo. Stack: pandas + LightGBM + greedy shedding planner + Streamlit.
- Outliers (> 1.5 x capacity, 10 rows) excluded to be safe.
