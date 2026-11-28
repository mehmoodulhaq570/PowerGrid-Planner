# Task B: demand, model comparison

Metric: RMSE in MW (lower is better). Same two folds for every model.
**Wins** = better than the current model on both folds.

| Model | Fold A | Fold B | Mean | vs current (mean) | Wins | Best parameters |
|---|---|---|---|---|---|---|
| current blend (LGB raw + relative) | 0.3407 | 0.4308 | 0.3858 | +0.0000 | no | leaves 63, min_leaf 100, lr 0.05, ff 0.8, bf 0.8, l2 1 |
| current LGB raw only | 0.3453 | 0.4379 | 0.3916 | +0.0058 | no | same |
| current LGB relative only | 0.3442 | 0.4400 | 0.3921 | +0.0063 | no | same |
| Ridge regression (baseline) | 0.6300 | 0.7805 | 0.7053 | +0.3195 | no | alpha 1, standardized, NaN = median |
| XGBoost (best of 2) | 0.3482 | 0.4399 | 0.3941 | +0.0083 | no | depth 8, eta 0.05, min_child_weight 20, subsample 0.8, colsample 0.8 |
| Blend: current + XGBoost (equal thirds) | 0.3404 | 0.4295 | 0.3849 | -0.0009 | yes | weights raw/relative/xgb 0.33/0.33/0.33 |
| Blend: current 80% + XGBoost 20% | 0.3402 | 0.4295 | 0.3848 | -0.0010 | yes | weights raw/relative/xgb 0.40/0.40/0.20 |
| current LGB raw @ lr 0.1 (search reference) | 0.3508 | 0.4420 | 0.3964 | +0.0106 | no | current settings, lr 0.1 |
| LGB raw tuned @ lr 0.1 | 0.3508 | 0.4420 | 0.3964 | +0.0106 | no | no setting beat current on both folds |
