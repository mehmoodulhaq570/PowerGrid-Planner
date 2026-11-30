"""Task A step 1: hour-level trip model, combined into a block probability.

p_block = 1 - prod over the 6 hours of (1 - p_hour). Compared with submission #2 (block model) on both
folds, plus a 50/50 rank blend of the two. Keep only if AUC is better on BOTH folds.
Run (from repo root): python experiments/a_boost/exp_hourly.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))                    # copied code in this folder
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "src"))  # shared code not copied here
import train_a  # noqa: E402
from features import fold_masks  # noqa: E402
FEAT = ROOT / "dataset" / "processed" / "features"   # read-only input data
from train_a import SEEDS, add_rates, block_pred_features  # noqa: E402

HOUR_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=400,
                   feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                   verbose=-1, num_threads=0)


def main():
    t0 = time.time()
    meta = json.loads((ROOT / "models" / "task_a_meta.json").read_text())        # submission #2
    train_a.PARAMS = dict({k: v for k, v in meta["params"].items() if k != "scale_pos_weight"},
                          verbose=-1, num_threads=0)
    base_cols = meta["features"]

    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)

    # hourly rows: label = a trip starts in that hour
    trips = pd.read_parquet(ROOT / "dataset" / "processed" / "train" / "trips.parquet")
    th = trips.assign(date=trips.trip_time.dt.normalize(), hour=trips.trip_time.dt.hour)
    th["cause"] = th["cause"].fillna("unknown")
    lab = th.groupby(["date", "feeder_id", "hour"]).size().gt(0).astype(int).rename("yh").reset_index()
    for c in ["overload", "equipment", "weather", "unknown"]:
        lc = th[th.cause == c].groupby(["date", "feeder_id", "hour"]).size().gt(0).astype(int).rename(f"y_{c}")
        lab = lab.merge(lc.reset_index(), on=["date", "feeder_id", "hour"], how="left")
    h = fb.drop(columns=["y"]).merge(lab, on=["date", "feeder_id", "hour"], how="left").fillna(0)
    h["block"] = h["hour"] // 6
    h["pred_cap_h"] = h["pred_oof"] / h["capacity"]
    h["pred_rel_h"] = h["pred_oof"] / h["level7"]
    h["pred_peak_frac"] = h["pred_oof"] / h.groupby(["date", "feeder_id"])["pred_oof"].transform("max")
    blockf = d[["date", "feeder_id", "block", "trips7_b", "trips1_b", "trips3", "trip_days7",
                "blocks_since_trip", "off_hours1", "volt7_min", "y"]]
    h = h.merge(blockf, on=["date", "feeder_id", "block"], how="inner")
    hcols = ["hour", "pred_oof", "pred_cap_h", "pred_rel_h", "pred_peak_frac", "level_cap", "peak_rel",
             "w_temp_c", "w_humidity", "w_wind_kmh", "w_rain_mm", "w_cloud_pct", "w_temp_c_diff", "w_tmax",
             "w_tmax_diff", "dow", "month", "holiday", "cat", "gs", "critical", "capacity", "age", "loss",
             "trips7", "trips1", "volt7", "shed_hours7", "off_hours7", "shed_frac_h",
             "trips7_b", "trips1_b", "trips3", "trip_days7", "blocks_since_trip", "off_hours1", "volt7_min",
             "rate_f", "rate_fb"]
    print(f"hourly rows {len(h)}, trip-hours {int(h.yh.sum())}  ({time.time() - t0:.0f}s)", flush=True)

    folds_b = fold_masks(d["date"])
    folds_h = fold_masks(h["date"])
    res = {}
    for fn in folds_b:
        trm, vam = folds_b[fn]
        tr, va = add_rates(d[trm], d[trm]), add_rates(d[vam], d[trm])
        pb = np.mean([m.predict(va[base_cols], num_iteration=m.best_iteration)
                      for m in (train_a.fit(tr, base_cols, va, seed=s) for s in SEEDS)], axis=0)
        ytrue = va["y"].values

        htrm, hvam = folds_h[fn]
        htr, hva = add_rates(h[htrm], d[trm]), add_rates(h[hvam], d[trm])
        ph = []
        for s in SEEDS:
            dtr = lgb.Dataset(htr[hcols], htr["yh"])
            dva = lgb.Dataset(hva[hcols], hva["yh"], reference=dtr)
            m = lgb.train(dict(HOUR_PARAMS, seed=s), dtr, 3000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            ph.append(m.predict(hva[hcols], num_iteration=m.best_iteration))
        hva = hva.assign(ph=np.mean(ph, axis=0))
        q = np.ones(len(hva))                              # P(no trip of any cause) per hour
        for c in ["overload", "equipment", "weather", "unknown"]:
            pc = []
            for s in SEEDS:
                dtr = lgb.Dataset(htr[hcols], htr[f"y_{c}"])
                dva = lgb.Dataset(hva[hcols], hva[f"y_{c}"], reference=dtr)
                m = lgb.train(dict(HOUR_PARAMS, seed=s), dtr, 3000, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(150, verbose=False)])
                pc.append(m.predict(hva[hcols], num_iteration=m.best_iteration))
            q *= 1 - np.mean(pc, axis=0)
        hva["pcause"] = 1 - q
        aggc = hva.groupby(["date", "feeder_id", "block"])["pcause"].apply(lambda p: 1 - np.prod(1 - p)).rename("p_cause")
        agg = hva.groupby(["date", "feeder_id", "block"])["ph"].apply(lambda p: 1 - np.prod(1 - p)).rename("p_hour")
        vb = va[["date", "feeder_id", "block"]].merge(agg.reset_index(), on=["date", "feeder_id", "block"], how="left")
        p_hour = vb["p_hour"].fillna(np.nanmean(vb["p_hour"])).values
        vb = vb.merge(aggc.reset_index(), on=["date", "feeder_id", "block"], how="left")
        p_cause = vb["p_cause"].fillna(np.nanmean(vb["p_cause"])).values
        hc = rankdata(p_hour) + rankdata(p_cause)
        blend = rankdata(pb) + rankdata(p_hour)
        blend_hi = 0.7 * rankdata(pb) + 0.3 * rankdata(p_hour)
        for name, p in [("sub2 block", pb), ("hourly", p_hour), ("blend 50/50", blend), ("blend 70/30", blend_hi),
                        ("per-cause", p_cause), ("hourly+cause", hc)]:
            res[(name, fn)] = roc_auc_score(ytrue, p)
            print(f"{name:13s} {fn}: AUC {res[(name, fn)]:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    fl = list(folds_b)
    print("\nvs sub2 block model:")
    for name in ["hourly", "blend 50/50", "blend 70/30", "per-cause", "hourly+cause"]:
        g = [res[(name, f)] - res[("sub2 block", f)] for f in fl]
        print(f"  {name:13s} {g[0]:+.4f} / {g[1]:+.4f}  -> {'BETTER ON BOTH' if min(g) > 0 else 'no'}")


if __name__ == "__main__":
    main()
