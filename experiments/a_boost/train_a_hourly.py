"""Task A, hour-level version: one LightGBM per seed predicts "a trip starts in this hour";
block probability = 1 - prod over its 6 hours of (1 - p_hour).

1. Fold check (same folds as src/train_a.py) -> AUC per fold and the F1 cut-off on pooled folds.
2. Final models on all training days -> experiments/a_boost/models/ (copy of models/ + hourly files).
Set CAUSES to the 4 causes to train one model per cause instead (step 2), else [] for one model.
Run (from repo root): python experiments/a_boost/train_a_hourly.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "src"))  # shared code not copied here
from features import fold_masks  # noqa: E402
from train_a import add_rates, block_pred_features, best_f1, report  # noqa: E402

FEAT = ROOT / "dataset" / "processed" / "features"
OUT = HERE / "models"
SEEDS = [42, 7, 2024]
CAUSES: list[str] = []        # [] = one model for all trips
HOUR_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=400,
                   feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                   verbose=-1, num_threads=0)
BLOCK_HIST = ["trips7_b", "trips1_b", "trips3", "trip_days7", "blocks_since_trip", "off_hours1", "volt7_min"]
HCOLS = ["hour", "pred_oof", "pred_cap_h", "pred_rel_h", "pred_peak_frac", "level_cap", "peak_rel",
         "w_temp_c", "w_humidity", "w_wind_kmh", "w_rain_mm", "w_cloud_pct", "w_temp_c_diff", "w_tmax",
         "w_tmax_diff", "dow", "month", "holiday", "cat", "gs", "critical", "capacity", "age", "loss",
         "trips7", "trips1", "volt7", "shed_hours7", "off_hours7", "shed_frac_h"] + BLOCK_HIST + ["rate_f", "rate_fb"]


def hourly_frame(fb: pd.DataFrame, fa: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """fb: Task B feature rows (feeder x hour), pred: Task B forecast for them, fa: Task A rows."""
    h = fb.drop(columns=["y"], errors="ignore").assign(pred_oof=pred)
    h["block"] = h["hour"] // 6
    h["pred_cap_h"] = h["pred_oof"] / h["capacity"]
    h["pred_rel_h"] = h["pred_oof"] / h["level7"]
    h["pred_peak_frac"] = h["pred_oof"] / h.groupby(["date", "feeder_id"])["pred_oof"].transform("max")
    keys = [k for k in ["window_id", "date", "feeder_id", "block"] if k in fa.columns and k in h.columns]
    return h.merge(fa[keys + BLOCK_HIST], on=keys, how="inner")


def to_block(h: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    keys = [k for k in ["window_id", "date", "feeder_id", "block"] if k in h.columns]
    return (h[keys].assign(p=p).groupby(keys)["p"].apply(lambda x: 1 - np.prod(1 - x))
            .rename("trip_prob").reset_index())


def labels(h: pd.DataFrame) -> pd.DataFrame:
    trips = pd.read_parquet(ROOT / "dataset" / "processed" / "train" / "trips.parquet")
    t = trips.assign(date=trips.trip_time.dt.normalize(), hour=trips.trip_time.dt.hour,
                     cause=trips["cause"].fillna("unknown"))
    out = h.copy()
    for name, sub in [("yh", t)] + [(f"y_{c}", t[t.cause == c]) for c in CAUSES]:
        lab = sub.groupby(["date", "feeder_id", "hour"]).size().gt(0).astype(int).rename(name).reset_index()
        out = out.merge(lab, on=["date", "feeder_id", "hour"], how="left").fillna({name: 0})
    return out


def fit_predict(htr, hva, targets, rounds=None):
    """Returns (p_hour for hva or None, models, best iterations)."""
    q = np.ones(len(hva)) if hva is not None else None
    models, iters = [], []
    for tgt in targets:
        ps = []
        for s in SEEDS:
            dtr = lgb.Dataset(htr[HCOLS], htr[tgt])
            if rounds is None:
                dva = lgb.Dataset(hva[HCOLS], hva[tgt], reference=dtr)
                m = lgb.train(dict(HOUR_PARAMS, seed=s), dtr, 3000, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(150, verbose=False)])
                iters.append(m.best_iteration)
                ps.append(m.predict(hva[HCOLS], num_iteration=m.best_iteration))
            else:
                m = lgb.train(dict(HOUR_PARAMS, seed=s), dtr, rounds[tgt])
            models.append((tgt, s, m))
        if ps:
            q *= 1 - np.mean(ps, axis=0)
    return (1 - q if q is not None else None), models, iters


def main():
    t0 = time.time()
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    h = labels(hourly_frame(fb, d, fb["pred_oof"].values))
    targets = [f"y_{c}" for c in CAUSES] or ["yh"]
    fb_folds, h_folds = fold_masks(d["date"]), fold_masks(h["date"])

    pooled_y, pooled_p, res, iters = [], [], {}, {t: [] for t in targets}
    for fn in fb_folds:
        trm, vam = fb_folds[fn]
        htr, hva = add_rates(h[h_folds[fn][0]], d[trm]), add_rates(h[h_folds[fn][1]], d[trm])
        p, _, it = fit_predict(htr, hva, targets)
        for i, t in enumerate(targets):
            iters[t] += it[i * len(SEEDS):(i + 1) * len(SEEDS)]
        blk = d[vam][["date", "feeder_id", "block", "y"]].merge(to_block(hva, p), on=["date", "feeder_id", "block"], how="left")
        blk["trip_prob"] = blk["trip_prob"].fillna(blk["trip_prob"].mean())
        res[fn] = blk
        pooled_y.append(blk["y"].values)
        pooled_p.append(blk["trip_prob"].values)
        print(f"{fn}: AUC {roc_auc_score(blk['y'], blk['trip_prob']):.4f}  ({time.time() - t0:.0f}s)", flush=True)

    y, p = np.concatenate(pooled_y), np.concatenate(pooled_p)
    th, f1 = best_f1(y, p)
    metrics = {fn: report(r["y"].values, r["trip_prob"].values, th) for fn, r in res.items()}
    print(f"cut-off {th:.3f}  pooled F1 {f1:.4f}  per fold F1 "
          + " / ".join(f"{m['f1']:.3f}" for m in metrics.values()), flush=True)

    # final models on all days
    hall = add_rates(h, d)
    rounds = {t: int(np.mean(iters[t]) * 1.1) for t in targets}
    _, models, _ = fit_predict(hall, None, targets, rounds)
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(ROOT / "models", OUT)                       # Task B and C stay as submission #2
    files = []
    for tgt, s, m in models:
        f = f"task_a_hourly_{tgt}_s{s}.txt"
        m.save_model(str(OUT / f))
        files.append(dict(target=tgt, seed=s, file=f))
    meta = json.loads((OUT / "task_a_meta.json").read_text())
    meta.update(hourly=dict(files=files, features=HCOLS, targets=targets, block_hist=BLOCK_HIST),
                threshold=float(th), pooled_f1=float(f1), metrics_at_threshold=metrics, chosen="hourly",
                cv={**meta.get("cv", {}), **{f"hourly|{fn}": dict(auc=m["auc"]) for fn, m in metrics.items()}})
    (OUT / "task_a_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {len(files)} hourly models to {OUT}  rounds {rounds}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
