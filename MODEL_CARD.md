# Model Card — FEEDER-24

## Data preparation
- Meter time shifted from UTC to PKT (+5 h). Exact duplicates dropped (2,273 train, 495 test).
- 7 feeders reported kW for part of train (35,684 readings). Fixed per period, divided by 1000.
- Each feeder-hour labelled: ok, missing, off (load 0 and voltage 0), partial (shed or trip for part
  of the hour), pickup (first hour back), stuck (repeated value), outlier, rearranged.
- Task B target = `ok` hours only (370k hours). Off, partial and pick-up hours are not demand.
- Pick-up measured in data: × 1.118 / 1.234 / 1.365 for k = 1 / 2 / 3, which matches replay rule 3.
- F12 split into F12 + F40 on 2026-02-01. Old F12 level not used as target.
- Train `complaints_24h` includes the block's own trip (leak). Replaced by the previous day's block 3
  value, which matches the test 00:00 snapshot.
- History gaps filled for features only: short gaps (≤ 2 h), same-hour median, day-profile
  interpolation. Train fill uses the past only.
- Details: `dataset/DATA_CLEANING.md`.

## Validation approach and results
_TODO_

## Model choices and tuning
_TODO_

## Classification cut-off (Task A)
_TODO_

## Safety margin for the shedding plan (Task C)
_TODO_

## Model size and full run time
- Cleaning: about 10 s for train + test.
