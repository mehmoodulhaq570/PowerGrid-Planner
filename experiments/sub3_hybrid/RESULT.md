# Sub #3 hybrid: tuned Task A + greedy Task C planner (from sub #2)

Built 28 Nov 2026 ~16:45. models/ and outputs/ were not touched.

- models/: Task B = sub #2 (identical files), Task A = tuned LightGBM (3 seeds, cut-off 0.130),
  task_c.json = sub #2 (greedy planner, margin 0.08, spread 2.0).
- outputs/: made with `predict.run(..., models_dir=experiments/sub3_hybrid/models)`.
  check_submission: ALL CHECKS PASSED. B and C identical to sub #2, only A differs.

## Is it better than sub #2?
| Check | Sub #2 | Hybrid |
|---|---|---|
| A AUC folds A / B | 0.770 / 0.805 | 0.771 / 0.810 |
| Backtest A AUC (mean of 4) | 0.776 | 0.778 (better in 2 of 4 cases) |
| Backtest A F1 (mean of 4) | 0.309 | 0.301 (worse in 4 of 4 cases) |
| B, C | - | identical |

Test predictions: rank correlation 0.986 with sub #2; 334 flags vs 301; 41 of 2,400 flags change.

Verdict: about the same. Expected change is within noise (roughly +0.03 points if A is scored on
AUC; slightly worse if F1 counts). Not a clear win.
