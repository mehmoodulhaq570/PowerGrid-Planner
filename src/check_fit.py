"""Underfit / overfit check: train vs validation score for smaller and bigger models, both folds.

Underfit = train and validation scores both weak and close, and a bigger model improves validation.
Overfit  = train score much better than validation, and a bigger model makes validation worse.

Run: python src/check_fit.py a     (Task A, about 1 min)
     python src/check_fit.py b     (Task B raw member, several minutes)
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, fold_masks  # noqa: E402

t0 = time.time()
task = sys.argv[1] if len(sys.argv) > 1 else "a"

if task == "a":
    import json
    from features import SUB4 as MODELS
    from train_a import PARAMS, add_rates, block_pred_features
    meta = json.loads((MODELS / "task_a_meta.json").read_text())
    cols = meta["features"]
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet").merge(
        pd.read_parquet(FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]],
        on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    sizes = {
        "small (current)": dict(num_leaves=15, min_data_in_leaf=200, lambda_l2=5.0),
        "medium": dict(num_leaves=31, min_data_in_leaf=100, lambda_l2=2.0),
        "large": dict(num_leaves=63, min_data_in_leaf=50, lambda_l2=1.0),
        "very large": dict(num_leaves=127, min_data_in_leaf=20, lambda_l2=0.0),
    }
    for name, sz in sizes.items():
        out = []
        for fname, (trm, vam) in fold_masks(d["date"]).items():
            tr, va = add_rates(d[trm], d[trm]), add_rates(d[vam], d[trm])
            p = dict(PARAMS, **sz)
            m = lgb.train(p, lgb.Dataset(tr[cols], tr["y"]), 3000,
                          valid_sets=[lgb.Dataset(va[cols], va["y"])],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            a_tr = roc_auc_score(tr["y"], m.predict(tr[cols], num_iteration=m.best_iteration))
            a_va = roc_auc_score(va["y"], m.predict(va[cols], num_iteration=m.best_iteration))
            out.append(f"{fname}: train AUC {a_tr:.4f}  val AUC {a_va:.4f}  gap {a_tr - a_va:.3f}  trees {m.best_iteration}")
        print(f"{name:16s} | " + " | ".join(out) + f"  ({time.time() - t0:.0f}s)", flush=True)

else:
    from train_b import PARAMS, feature_cols, prep
    df = prep(pd.read_parquet(FEAT / "train_b.parquet"))
    d = df[df["y"].notna() & df["level7"].notna()].reset_index(drop=True)
    cols = feature_cols(d, True)
    sizes = {
        "small": dict(num_leaves=31, min_data_in_leaf=200),
        "current": dict(num_leaves=63, min_data_in_leaf=100),
        "large": dict(num_leaves=255, min_data_in_leaf=50),
    }
    for name, sz in sizes.items():
        out = []
        for fname, (trm, vam) in fold_masks(d["date"]).items():
            tr, va = d[trm], d[vam]
            p = dict(PARAMS, **sz)
            dtr = lgb.Dataset(tr[cols], tr["y"], categorical_feature=["feeder_idx"])
            m = lgb.train(p, dtr, 3000, valid_sets=[lgb.Dataset(va[cols], va["y"], reference=dtr)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            r = lambda x: float(np.sqrt(np.mean((x["y"] - m.predict(x[cols], num_iteration=m.best_iteration)) ** 2)))
            sample = tr.sample(min(len(tr), 100000), random_state=0)
            r_tr, r_va = r(sample), r(va)
            out.append(f"{fname}: train RMSE {r_tr:.4f}  val RMSE {r_va:.4f}  trees {m.best_iteration}")
        print(f"{name:8s} | " + " | ".join(out) + f"  ({time.time() - t0:.0f}s)", flush=True)
