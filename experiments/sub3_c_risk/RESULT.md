# Sub #3 candidate: Sub #2 A and B + risk-aware Task C planner (errors x1.3)

Built 28 Nov 2026 ~16:48. models/ and outputs/ were not touched.

- models/: copy of models_sub2/ + task_c_resid.parquet (past forecast errors) and task_c.json with
  planner "risk", 40 scenarios, error scale 1.3, no local search.
- outputs/: made with `predict.run(..., models_dir=experiments/sub3_c_risk/models)`.
  check_submission: ALL CHECKS PASSED. A and B are identical to Sub #2. Only C differs.
  C is identical to outputs_sub3_x13/ (C does not depend on A), so the x1.3 backtest below applies.

## Is it better than Sub #2? (Task C cost, lower is better)
| Check | Sub #2 (greedy) | Risk x1.0 | Risk x1.3 (this) |
|---|---|---|---|
| Validation, 920 station-days, fold A | 166,035 | 161,234 | 162,382 |
| Validation, fold B | 101,128 | 99,163 | 96,699 |
| Validation total | 267,163 | 260,398 (-2.5%) | 259,081 (-3.0%) |
| Backtest case 1 | 14,742 | 14,500 | 14,235 |
| Backtest case 2 | 15,318 | 14,272 | 14,073 |
| Backtest case 3 (May-Jun) | 16,789 | 17,484 (worse) | 16,501 |
| Backtest case 4 (May-Jun) | 15,515 | 15,544 | 14,797 |
| Backtest saving vs shed-nothing | 0.717 | 0.7205 | 0.730 |
| Local points (30 x saving) | 21.51 | 21.61 | 21.90 (+0.38) |

The error scale (1.0 / 1.3 / 1.6) was chosen on the 920 validation days: -2.5% / -3.0% / -2.2%.
The x1.3 version is better than Sub #2 on both folds and in all 4 backtest cases.
Run time of the full test run: about 58 s (Sub #2: about 20 s).
