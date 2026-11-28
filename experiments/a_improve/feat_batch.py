"""Quick test of extra Task A features on both folds (3 seeds, same params as the submitted model)."""
import json
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")   # read-only use of the main feature files
from features import FEAT, fold_masks
from train_a import PARAMS, add_rates, block_pred_features

meta = json.load(open("models/task_a_meta.json"))
cols = meta["features"]
fa = pd.read_parquet(FEAT / "train_a.parquet")
fb = pd.read_parquet(FEAT / "train_b.parquet").merge(
    pd.read_parquet(FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]],
    on=["date", "feeder_id", "hour"], how="left")
fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
d = fa[fa["y"].notna()].reset_index(drop=True)


def add_extra(df, train_rows):
    prior, k = train_rows["y"].mean(), 100
    g = train_rows.groupby(["feeder_id", "month"])["y"].agg(["sum", "count"])
    r = ((g["sum"] + prior * k) / (g["count"] + k)).rename("rate_fm")
    df = df.drop(columns=["rate_fm"], errors="ignore").merge(r, left_on=["feeder_id", "month"], right_index=True, how="left")
    df["rate_fm"] = df["rate_fm"].fillna(prior)
    df["heat_load"] = df["w_temp_bmax"] * df["pred_cap"]
    df["wind_rate"] = df["w_wind_bmax"] * df["rate_fb"]
    df["trips_x_rate"] = df["trips7"] * df["rate_fb"]
    df["rate_ratio"] = df["rate_fb"] / df["rate_f"]
    return df


extra = ["rate_fm", "heat_load", "wind_rate", "trips_x_rate", "rate_ratio"]
sets = {"current": cols, "+all extra": cols + extra, "+rate_fm": cols + ["rate_fm"],
        "+interactions": cols + ["heat_load", "wind_rate", "trips_x_rate", "rate_ratio"]}
folds = {}
for f, (trm, vam) in fold_masks(d["date"]).items():
    tr = add_extra(add_rates(d[trm], d[trm]), d[trm])
    va = add_extra(add_rates(d[vam], d[trm]), d[trm])
    folds[f] = (tr, va)
for name, cs in sets.items():
    out = []
    for f, (tr, va) in folds.items():
        ps = []
        for s in (42, 7, 2024):
            m = lgb.train(dict(PARAMS, seed=s, num_threads=6), lgb.Dataset(tr[cs], tr["y"]), 3000,
                          valid_sets=[lgb.Dataset(va[cs], va["y"])], callbacks=[lgb.early_stopping(150, verbose=False)])
            ps.append(m.predict(va[cs], num_iteration=m.best_iteration))
        out.append(round(roc_auc_score(va["y"], np.mean(ps, 0)), 4))
    print(f"{name:15s} AUC fold A / B: {out}", flush=True)
