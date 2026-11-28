# FEEDER-24 project rules

Competition project. Deadline 6:00 PM, 28 Nov 2026. Solo.

## Source of truth
- `COMPETITION_INFO.md`: rules, tasks, scoring, dataset facts and data problems (from the PDF and our checks).
- `PLAN.md`: our architecture, approach and time plan.
- Before any key decision (cleaning, features, validation, model choice, cut-off, safety margin, submission, app design), check it against both files.
- If a decision breaks a rule in `COMPETITION_INFO.md`, stop and tell me.
- If a decision changes the plan, update `PLAN.md` and note it in `.claude/session.md`.

## Hard rules (from the PDF)
- No external data.
- Never tune on the scoreboard. Choose the cut-off and the safety margin on our own validation.
- Every submitted number must come from code. No hand edits, no hardcoded predictions.
- Max 6 submissions. Submit only when validation improves.
- The app must run saved models on any test-style folder, with no code edits.
- Keep `MODEL_CARD.md` updated as we go.

## Working
- Raw data in `FEEDER-24_data/data/` is read-only.
- Prefer small, fast models (size and speed are judged).
