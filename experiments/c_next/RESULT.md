# Better planner for Task C (`planner_next.py`)

**Result: kept.** With the new forecast, cost falls 13.4% on the 920 validation station-days (better on both folds) and
14.1% on the 4 corrected backtest cases (better on all 4).

## How it works

1. **Scenarios.** Every usable past day is a scenario (about 480, no random draw). Errors are about 7% of a feeder's load in
   every month and hour, with no bias and almost no link between feeders. So each past error is scaled by
   today's forecast / that day's forecast, feeder by feeder, then x 1.1. A missing error takes the same feeder's and
   hour's error of another day, not 0.
2. **Search.** Mean cost is a sum over hours. With the other feeders fixed, the best 24-hour schedule of one feeder, or of two
   together, is found exactly (dynamic programming over shed hours in a row and shed hours today). We repeat over all
   feeders and pairs until nothing improves, from 11 starts (best 2 get the full search), then 5 small shakes.
   This finds add, remove, shift and swap moves, and it may leave an hour to overload if that is cheapest.
3. The reserve is different for every hour by itself: it follows from the scenarios. No margin is set.

## Step 1. Same forecast as Submission #4 (Task B out-of-fold forecast, `tune_c.truth_table`)

920 station-days of `src/tune_c_risk.py`, supply = forecast x test ratio. Cost, lower is better.
"Better / worse" = station-days against the submitted planner. Interval = paired bootstrap by date, 90%, of the total change.

| Planner | Fold A | Fold B | Total | Better / worse | Change (90% interval) |
|---|---|---|---|---|---|
| Submitted: 40 scenarios x 1.3 | 162,382 | 96,699 | 259,081 | | |
| 1. All past days (about 480), errors scaled with the load, greedy candidates only | 158,817 | 97,914 | 256,731 | 409 / 301 | -2,350 (-5,850 to +1,123) |
| 2. + exact day search, one feeder at a time | 152,555 | 94,004 | 246,559 | 522 / 319 | -12,522 (-16,077 to -9,021) |
| 3. + pairs of feeders, several starts, shakes = **new planner** | **139,908** | **86,666** | **226,574** | 633 / 216 | **-32,507 (-36,038 to -29,071), -12.5%** |

Backtest, held-out models, same forecast (run once):

| Planner | Case 1 | Case 2 | Case 3 | Case 4 | Mean |
|---|---|---|---|---|---|
| Submitted | 14,235 | 14,073 | 16,501 | 14,797 | 14,902 |
| **New planner** | **12,162** | **12,274** | **15,170** | **13,279** | **13,221 (-11.3%)** |

Settings here: errors scaled with station load, x 1.0. Rows 1 to 3 counted a missing error as 0; the backtest already used the
fill of point 1 above. Every number in this table comes from truth that was later corrected, see step 2.

## Step 2. New forecast, corrected truth and supply (final numbers)

Forecast: `experiments/b_boost/train_b_oof.parquet`. Truth: `experiments/v5/truth.parquet`. Supply = true station demand x
(available_mw / new forecast) profile of the real test. Errors only from days more than 7 days away. GS2 days before
2026-02-01 are played without F12 and F40, because no comparable forecast exists.

| Forecast + planner | Fold A | Fold B | Total | Overload | Shed | Penalties |
|---|---|---|---|---|---|---|
| Submission #4 + current (40 scenarios x 1.3) | 126,659 | 74,321 | 200,980 | 9,203 | 151,366 | 40,410 |
| New forecast + current planner | 105,536 | 58,864 | 164,400 | 15,219 | 121,491 | 27,690 |
| **New forecast + new planner** | **91,047** | **51,271** | **142,318** | 16,517 | 116,305 | 9,495 |

New against current planner, same forecast: -22,082 (-13.4%), 90% interval -24,498 to -19,768. Better / worse / same
station-days: 644 / 171 / 105. Settings were chosen on every other day; the days not used for choosing give the same
-13.4% (-13,048 to -9,625).

**Error scale** (one pass, 460 station-days):

| Setting | Fold A | Fold B | Total | Cost the planner expected |
|---|---|---|---|---|
| Per feeder x 1.0 | 46,200 | 24,218 | 70,418 | 67,509 |
| **Per feeder x 1.1** | 46,144 | 23,342 | **69,486** | 70,211 |
| Per feeder x 1.2 | 45,972 | 23,642 | 69,614 | 72,475 |
| Per station x 1.0 | 45,737 | 23,367 | 69,104 | 67,349 |
| Errors in MW x 1.0 | 46,379 | 23,942 | 70,321 | 66,685 |

All five are within noise (about 1%). We took x 1.1 per feeder: it matches how the errors behave, and the cost it expects is
closest to the real one.

**Backtest, corrected truth and supply, held-out models, case period out of the pool (run once):**

| Planner | Case 1 | Case 2 | Case 3 | Case 4 | Mean | Saving | Overload hours |
|---|---|---|---|---|---|---|---|
| Current | 11,110 | 10,673 | 11,566 | 9,722 | 10,768 | 0.801 | 24.8 |
| **New** | **9,504** | **9,423** | **9,725** | **8,328** | **9,245 (-14.1%)** | **0.829** | 23.8 |

Case 2 has more overload hours than before (37 against 25) and is still cheaper.

## Did not help

| Tried (step 1 data, every other day) | Result |
|---|---|
| More scenarios without the better search | -0.9%, worse on fold B. The search gives the gain |
| Errors x 1.3 or x 1.2 | about 1 to 2% worse once all days are used |
| Counting near-overloads softly (2% of load) | +0.1% |
| Prefer days of the same season (45 days) | -0.5% on one check, +1.1% on the other |

Not tried: exact solver (CP-SAT) and beam search. On 16 station-days, 20 shakes instead of 5 lowered the expected cost by only 0.3%.

## Doubts

- About 12% of the true hours, mostly peak hours, are filled by the demand formula plus noise, for validation and backtest alike.
  The filled noise has the same shape the planner expects.
- We do not know how the organisers made the supply. Step 1 (supply from the forecast) and step 2 (supply from true demand)
  give the same gain, so it does not hang on that.
- The backtest days lie inside the fold periods, so it checks the held-out models and pool, not new days.

## Use it

```python
from planner_next import ErrorPool, plan_all_risk
pool = ErrorPool(pd.read_parquet("task_c_resid.parquet"))      # date, feeder_id, hour, resid, pred
det  = plan_all_risk(det, pool, scale=1.1)                     # same input and output as planner_risk.plan_all_risk
```

- Pool: `cases.pool_v5()` (all days) or `cases.pool_v5((from, to))` (without a period). It needs the `pred` column. Without it
  errors stay in MW: it still works, about 1% worse.
- `ErrorPool` also works with `planner_risk.plan_outlook`. `S`, `seed` and `local_search` are ignored; same input, same plan.
- Time: about 50 s for the 75 station-days of the real test on one core. `starts=1, shakes=0` takes about a third, for about 2% more expected cost (16 station-days).

```
export C_NEXT_CACHE=/some/scratch/folder
python experiments/c_next/validate_next.py baseline_new --basis=v5 --set=all
python experiments/c_next/validate_next.py f1.1 "rel='feeder'" scale=1.1 --basis=v5 --set=all
python experiments/c_next/compare.py v5_main_f1.1_all v5_main_baseline_new_all
python experiments/c_next/backtest_v5.py next:
python -m pytest experiments/c_next/test_planner_next.py
```

`results/`: cost per station-day (step 2) and the backtest table.
