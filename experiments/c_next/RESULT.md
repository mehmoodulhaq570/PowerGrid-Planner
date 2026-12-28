# Better planner for Task C (`planner_next.py`)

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
