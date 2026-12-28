# Version 5: the best of three trees (28 Dec 2026)

Demand formula (B, `experiments/b_boost`), hazard model (A, `experiments/a_next`), whole-day planner
(C, `experiments/c_next`). `models/` is still Submission #4. No scoreboard was used for any choice.

## Against Submission #4

| Task | Check | Submission #4 | Version 5 |
|---|---|---|---|
| A | AUC, fold A / B | 0.772 / 0.808 | **0.779 / 0.821** |
| A | F1 at the cut-off, fold A / B | 0.288 / 0.393 | **0.295 / 0.422** |
| A | Backtest AUC / F1 | 0.782 / 0.300 | **0.791 / 0.329** (F1 better in 3 of 4 cases) |
| B | RMSE in MW, fold A / B | 0.341 / 0.431 | **0.307 / 0.367** |
| B | Backtest RMSE, measured hours | 0.405 | **0.350** |
| B | Last history day of the 15 real test windows, clean hours | 0.349 | **0.223** (better in 15 of 15) |
| C | 920 validation station-days, corrected demand | 200,980 | **142,318** (-29%) |
| C | Backtest cost, corrected demand | 12,579 | **9,262** (-26%, better in 4 of 4) |
| C | Backtest cost, original answers | 14,902 | **14,278** (-4%, better in 3 of 4) |
| | Saved models | 17.8 MB | **4.9 MB** |
| | Full run, 15 windows, one core | about 20 s | about 60 s |

## Why there are two backtests for Task C
The original answers guess the demand of hours without a reading (about 12%, mostly peak shedding hours) from the
median of nearby days. On hidden peak hours that guess is wrong by 0.81 MW. `truth.py` fills them with an error of
0.22 MW. It uses the same kind of formula as the new Task B model, fitted on all days, plus noise. This can favour
version 5 a little, so both results are shown.

## What to keep in mind
- The formula's shape was found by looking at all training days. All fitted numbers exclude the held-out period.
- Task A is near its ceiling. The F1 gain is the least certain one.
- The planner has the lowest cost but accepts more overload hours than Submission #4 (24 against 11 per case).
- The app's overload chance is still too low on the backtest: 17 hours expected, 24 real. On validation it fits.
- The public board is closed, so nothing here can be compared with the top team's score.

## Reproduce
```
pip install torch catboost                                   # training only, not needed to predict
python experiments/b_boost/train_b2.py                       # and again with --folds, then with --oof
python experiments/v5/truth.py
python experiments/v5/build.py final heldout backtest
python experiments/v5/score_true.py
python src/predict.py dataset/raw/test experiments/v5/outputs experiments/v5/models
```
`check_planner.py`: search effort and the overload chance. Settings of the planner: `planner.json`.
