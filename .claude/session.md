# Session notes — FEEDER-24 (Technoverse 5.0, 28 Nov 2026, deadline 6:00 PM)

## Done
- Read problem PDF and did first EDA of data in FEEDER-24_data/data.

## Data findings so far
- Meter `ts` is UTC; PKT = UTC+5 (peak load at UTC 13-14 = PKT 18-19).
- 7 feeders (F04, F05, F13, F15, F24, F26, F33) report load in kW (~1000x) for part of the train period. Test has none.
- 2,273 exact duplicate meter rows. Missing hours (some feeders have only ~3.6k of 11.7k rows).
- 32k rows with load=0 and voltage=0: feeder was off (shed/trip). Demand target must not learn from these.
- Shedding log: dates DD/MM/YYYY, some slots cross midnight.
- Train complaints_24h looks leaky (mean 6.7 when trip=1 vs 2.2); test is a 00:00 snapshot.
- Trip base rate ~5.3%, higher in blocks 2-3.

- Full reference doc in COMPETITION_INFO.md (PDF + dataset + data issues).

## Left to do
- Task A, B, C models; MVP app; MODEL_CARD.md.

## Decisions
- Solo participant. Plan and architecture are in PLAN.md.
- Stack: pandas + LightGBM + greedy shedding planner + Streamlit app.
