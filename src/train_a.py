"""Task A: trip risk per feeder x day x 6-hour block (LightGBM classifier).

Uses Task B out-of-fold demand predictions as features (no leak), validates on both folds,
chooses the trip_flag cut-off on validation (best F1), trains the final model on all data.

Run: python src/train_a.py   (after src/train_b.py)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, fold_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
NON_FEAT = {"window_id", "date", "feeder_id", "y"}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, num_threads=0, seed=42)
MAX_ROUNDS = 3000


def block_pred_features(fb: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Aggregate hourly Task B predictions to blocks."""
    b = fb[["date", "feeder_id", "hour", "capacity", "level7"]].assign(pred=pred, block=fb["hour"] // 6)
    g = b.groupby(["date", "feeder_id", "block"], sort=False)
    out = g.agg(pred_bmax=("pred", "max"), pred_bmean=("pred", "mean"), cap=("capacity", "first"),
                lev=("level7", "first")).reset_index()
    out["pred_cap"] = out["pred_bmax"] / out["cap"]
    out["pred_rel"] = out["pred_bmax"] / out["lev"]
    day = b.groupby(["date", "feeder_id"]).pred.max().rename("pred_daymax").reset_index()
    out = out.merge(day, on=["date", "feeder_id"])
    out["pred_day_cap"] = out["pred_daymax"] / out["cap"]
    return out.drop(columns=["cap", "lev"])


def add_rates(df: pd.DataFrame, train_rows: pd.DataFrame) -> pd.DataFrame:
    """Long-run trip rate per feeder and per feeder x block, from training rows only (smoothed)."""
    prior, k = train_rows["y"].mean(), 200
    f = train_rows.groupby("feeder_id")["y"].agg(["sum", "count"])
    fb = train_rows.groupby(["feeder_id", "block"])["y"].agg(["sum", "count"])
    rf = ((f["sum"] + prior * k) / (f["count"] + k)).rename("rate_f")
    rfb = ((fb["sum"] + prior * k) / (fb["count"] + k)).rename("rate_fb")
    df = df.drop(columns=["rate_f", "rate_fb"], errors="ignore")
    df = df.merge(rf, left_on="feeder_id", right_index=True, how="left")
    df = df.merge(rfb, left_on=["feeder_id", "block"], right_index=True, how="left")
    return df.fillna({"rate_f": prior, "rate_fb": prior})


def best_f1(y, p):
    ths = np.linspace(0.02, 0.6, 117)
    f1s = [f1_score(y, p >= t) for t in ths]
    i = int(np.argmax(f1s))
    return ths[i], f1s[i]


def fit(tr, cols, va=None, rounds=None):
    dtr = lgb.Dataset(tr[cols], tr["y"])
    if rounds is None:
        dva = lgb.Dataset(va[cols], va["y"], reference=dtr)
        return lgb.train(PARAMS, dtr, MAX_ROUNDS, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(150, verbose=False)])
    return lgb.train(PARAMS, dtr, rounds)


def main():
    t0 = time.time()
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    folds = fold_masks(d["date"])

    all_cols = [c for c in d.columns if c not in NON_FEAT] + ["rate_f", "rate_fb"]
    variants = {"all": all_cols, "no_complaints": [c for c in all_cols if c != "complaints"]}
    res, iters, oof_val = {}, {}, {}
    for vname, cols in variants.items():
        for fname, (trm, vam) in folds.items():
            tr = add_rates(d[trm], d[trm])
            va = add_rates(d[vam], d[trm])
            m = fit(tr, cols, va)
            p = m.predict(va[cols], num_iteration=m.best_iteration)
            th, f1 = best_f1(va["y"], p)
            res[(vname, fname)] = dict(auc=roc_auc_score(va["y"], p), best_th=th, best_f1=f1, iters=m.best_iteration)
            iters.setdefault(vname, []).append(m.best_iteration)
            oof_val[(vname, fname)] = (va["y"].values, p)
            print(f"{vname:14s} {fname}: AUC {res[(vname, fname)]['auc']:.4f}  best F1 {f1:.4f} at {th:.3f}"
                  f"  iters {m.best_iteration}  ({time.time() - t0:.0f}s)", flush=True)

    score = {v: np.mean([res[(v, f)]["auc"] for f in folds]) for v in variants}
    best = max(score, key=score.get)
    cols = variants[best]
    # cut-off: best F1 on both validation folds pooled
    y_all = np.concatenate([oof_val[(best, f)][0] for f in folds])
    p_all = np.concatenate([oof_val[(best, f)][1] for f in folds])
    th, f1_pool = best_f1(y_all, p_all)
    per_fold = {f: float(f1_score(oof_val[(best, f)][0], oof_val[(best, f)][1] >= th)) for f in folds}
    print(f"\nBEST: {best} (mean AUC {score[best]:.4f}).  CUT-OFF {th:.3f}: pooled F1 {f1_pool:.4f}, per fold {per_fold}")

    rounds = int(np.mean(iters[best]) * 1.1)
    full = add_rates(d, d)
    final = fit(full, cols, rounds=rounds)
    MODELS.mkdir(exist_ok=True)
    final.save_model(str(MODELS / "task_a.txt"))
    # trip rates for test time (from all training rows)
    prior, k = d["y"].mean(), 200
    rates = full.groupby(["feeder_id", "block"])[["rate_f", "rate_fb"]].first().reset_index()
    rates.to_parquet(MODELS / "task_a_rates.parquet", index=False)
    imp = pd.Series(final.feature_importance("gain"), index=cols).sort_values(ascending=False)
    meta = dict(features=cols, rounds=rounds, params=PARAMS, threshold=float(th), chosen=best,
                pooled_f1=float(f1_pool), f1_per_fold=per_fold, prior=float(prior),
                cv={f"{v}|{f}": r for (v, f), r in res.items()},
                top_features=(imp / imp.sum()).round(4).head(15).to_dict())
    (MODELS / "task_a_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print("top features:", {k: round(v, 3) for k, v in meta["top_features"].items()})
    print(f"saved models/task_a.txt ({(MODELS / 'task_a.txt').stat().st_size / 1e6:.2f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
