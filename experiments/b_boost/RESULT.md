# Task B boost: rebuilt demand + formula model

**Result: kept. Better on both folds, on every backtest case, and about 100 KB instead of LightGBM files.**

## What we found in the data

1. **The pick-up rule also counts half hours.** The meter follows
   `load = demand x (share of hour on) x (1 + 0.12 x min(k, 3))`, where k counts hours in a row with the feeder
   on for **half the hour or less** (we only counted fully off hours). So about 6,900 hours that `clean.py` calls `ok`
   still carry a 12 to 36% surge (the hour after a :30 shed). They were in our training target and in our scores.
2. **About 2,300 half-hour outages are not in the logs.** They read near half of the usual demand and were also `ok`.
3. **Demand follows a simple formula.** Feeder shape by hour, cooling above about 23 degC (stronger when humid), heating
   below about 12 degC, weekday / holiday / Ramadan factors, and **rooftop solar that grows every month**: midday load of
   residential feeders falls with sun and rises with cloud. The current features cannot show this growth clearly.
4. **The rest is noise.** About 6% per hour, gone after a few hours, no memory from day to day. A tree model on the
   leftovers finds almost nothing.
5. **The test weather forecast is noisy hour to hour** (temperature 0.64 degC, humidity 5.6, cloud 10, measured from
   the forecast itself). A filter learned on training weather removes part of it.

## Steps (RMSE in MW, models never saw the fold)

- **Original** = the `demand` column, the target behind our old 0.341 / 0.431. It contains the bad hours of points 1 and 2.
- **Clean** = the same hours without those bad ones. **All rebuilt** = every hour with a usable reading, demand rebuilt.

| Step | Original A / B | Clean A / B | Kept |
|---|---|---|---|
| Current (2 LightGBM) | 0.3411 / 0.4314 | 0.2543 / 0.3247 | |
| Same models, history rebuilt | 0.3343 / 0.4187 | 0.2467 / 0.3103 | |
| Same models, history rebuilt + bad hours out of the target | 0.3315 / 0.4111 | 0.2426 / 0.2987 | |
| Formula model, level and solar size from 7 days | 0.3082 / 0.3703 | 0.2115 / 0.2412 | yes |
| + error of the last hours carried over | 0.3071 / 0.3692 | 0.2098 / 0.2398 | yes |
| + small tree correction (CatBoost, read with numpy) = **final** | **0.3067 / 0.3670** | **0.2091 / 0.2381** | yes |

All rebuilt hours: current 0.2674 / 0.3501, final **0.2161 / 0.2548**. If the noise is 5.85% of use, the lowest possible
clean RMSE is about 0.200 / 0.229.

Out-of-fold over all training days: original 0.3311 -> 0.2893, clean 0.2569 -> 0.2029, all rebuilt 0.2704 -> 0.2117.

## Backtest (4 cases, held-out models, mean)

| Model | RMSE all | RMSE measured | R2 all | RMSE clean | RMSE all rebuilt |
|---|---|---|---|---|---|
| Current | 0.545 | 0.405 | 0.915 | 0.304 | 0.324 |
| Boost, raw forecast weather | 0.519 | 0.366 | 0.923 | 0.256 | 0.268 |
| **Boost (final)** | **0.507** | **0.350** | **0.927** | **0.233** | **0.244** |

"All" stays high because `answer_b.csv` was made with the old pick-up rule and fills off hours with a median of nearby days.

## Did not help (or not on both folds)

| Tried on top of the formula model | Clean A / B | Compare with (formula + carry) |
|---|---|---|
| LightGBM correction | 0.2099 / 0.2389 | 0.2098 / 0.2398 |
| XGBoost correction | 0.2097 / 0.2396 | tiny gain, CatBoost is better |
| Neural net (feeder + hour embeddings) | 0.2113 / 0.2400 | worse |
| Mean of the 3 tree models | 0.2095 / 0.2388 | worse than CatBoost alone (0.2093 / 0.2385) |
| All 4 averaged | 0.2092 / 0.2386 | same as CatBoost alone |
| Same-hour error of the past week as extra carry | 0.2107 / 0.2403 | worse |

Not tried: more seeds, features from other feeders of the same type (errors of different feeders are
almost unrelated, correlation 0.02, so there is nothing to borrow).

## Doubts

- The formula (solar, humidity, pick-up rule) was found by looking at **all** training days, the fold periods included.
  All numbers in it are fitted without the fold. The few settings (level 0.01, solar 0.03) were compared on both folds,
  but the result barely moves with them.
- Clean hours are picked with the held-out formula model (reading below 67% of usual = unlogged outage), which could favour it
  slightly. The original target has no such choice and shows the same gain.
- Solar and level lines are extended up to 4 months past the training data. On the folds the lines were off by about 0.03 in
  solar size and 1% in level, and the 7 days of history correct part of that.
- The noise filter measures the forecast noise from the test folder's weather only. It uses no readings of the target day.

## Files and commands

Model: `models/` (0.1 MB). Forecast for 15 windows: 0.4 s after cleaning (cleaning about 14 s on the shared machine).
At predict time only numpy and pandas are needed (torch and catboost only for training).

```
python experiments/b_boost/train_b2.py                      # final models, about 90 s
python experiments/b_boost/train_b2.py --folds              # held-out models + fold scores (--period for one)
python experiments/b_boost/train_b2.py --oof                # train_b_oof.parquet, about 7 min
python experiments/b_boost/backtest_b2.py                   # backtest_b2.csv
python experiments/b_boost/predict_b2.py dataset/raw/test out.csv
```

`train_b_oof.parquet`: `y` is the old `demand` target, as in `src/train_b.py`. `y_clean` and `y_full` are the corrected ones.
