# Task A: trip risk, model comparison

Metric: ROC-AUC (higher is better). Same two folds for every model.
**Wins** = better than the current model on both folds.

| Model | Fold A | Fold B | Mean | vs current (mean) | Wins | Best parameters |
|---|---|---|---|---|---|---|
| current LightGBM (3 seeds) | 0.7702 | 0.8046 | 0.7874 | +0.0000 | no | leaves 15, min_leaf 200, lr 0.03, ff 0.8, bf 0.8, l2 5 |
| current LightGBM (1 seed) | 0.7696 | 0.8036 | 0.7866 | -0.0008 | no | same, seed 42 only |
| LightGBM tuned (best of 30, 1 seed) | 0.7716 | 0.8097 | 0.7907 | +0.0033 | yes | {"num_leaves": 15, "min_data_in_leaf": 200, "learning_rate": 0.02, "feature_fraction": 0.69, "bagging_fraction": 0.63, "lambda_l2": 20.0, "lambda_l1": 0.5, "max_depth": 4, "extra_trees": true} trees {'A': 776, 'B': 665} |
| LightGBM tuned (3 seeds) | 0.7711 | 0.8100 | 0.7905 | +0.0032 | yes | best of 30, 3 seeds |
| XGBoost (best of 6) | 0.7703 | 0.8057 | 0.7880 | +0.0006 | yes | {"max_depth": 3, "min_child_weight": 20, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5} |
| Logistic regression (baseline) | 0.7566 | 0.7888 | 0.7727 | -0.0147 | no | C 0.5, standardized, NaN = median |
| Blend: current LGB + XGBoost | 0.7706 | 0.8055 | 0.7881 | +0.0007 | yes | rank average |
| Blend: tuned LGB + XGBoost | 0.7713 | 0.8086 | 0.7900 | +0.0026 | yes | rank average |
| Blend: current + tuned LGB + XGBoost | 0.7712 | 0.8075 | 0.7894 | +0.0020 | yes | rank average |
