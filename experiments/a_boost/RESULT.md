# Task A boost (28 Nov 2026, 16:50-17:15)

Folder has its own copy of the code. Main src/, models/, outputs/ not changed by this work.

| Version | AUC fold A | AUC fold B | Pooled F1 | Kept? |
|---|---|---|---|---|
| Sub #2 block model | 0.7702 | 0.8046 | 0.334 (cut 0.135) | baseline |
| Step 1: hour-level model, p_block = 1 - prod(1 - p_hour) | 0.7717 | 0.8081 | 0.336 (cut 0.145) | YES, better on both folds |
| Blend hourly + block (50/50, 70/30) | +0.0010 / +0.0021 | | | weaker than hourly alone |
| Step 2: one hourly model per trip cause | 0.7687 | 0.8097 | | NO, worse on fold A |
| Trip-cause history features (experiments/a_cause) | +0.0000 | +0.0002 | | NO, noise |

Expected effect: about +0.002 to +0.004 AUC, i.e. roughly +0.03 to +0.05 points if A ~ 15 x AUC.
Not the 1.5 points hoped for. Not backtested (4-case harness) yet.

Files: models/ (Task B + C = sub #2 exactly, Task A hourly: task_a_hourly_yh_s*.txt, cut-off 0.145),
outputs/ (check_submission PASSED; B and C byte-identical to sub #2, only A differs; 277 flags vs 301;
rank correlation with sub #2 = 0.988). Logs: step1_hourly.log, step2_cause.log, train_hourly.log.
