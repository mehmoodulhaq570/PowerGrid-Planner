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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, RETRAIN, fold_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = RETRAIN
NON_FEAT = {"window_id", "date", "feeder_id", "y"}
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
              verbose=-1, num_threads=0, seed=42)
# Tuned setting (src/model_search.py a): better AUC on both folds (0.771 / 0.810), but backtest F1 worse
# in 4 of 4 cases and AUC better in only 2 of 4, so NOT used for the submitted models.
TUNED_PARAMS = dict(PARAMS, learning_rate=0.02, feature_fraction=0.69, bagging_fraction=0.63, lambda_l2=20.0,
                    lambda_l1=0.5, max_depth=4, extra_trees=True)
MAX_ROUNDS = 3000


def block_pred_features(fb: pd.DataFrame, pred: np.ndarray, day=("date", "feeder_id")) -> pd.DataFrame:
    """Aggregate hourly Task B predictions to blocks. day: columns that identify one feeder-day
    (add window_id for test folders, where two windows may share a target day)."""
    day = list(day)
    b = fb[day + ["hour", "capacity", "level7"]].assign(pred=pred, block=fb["hour"] // 6)
    g = b.groupby(day + ["block"], sort=False)
    out = g.agg(pred_bmax=("pred", "max"), pred_bmean=("pred", "mean"), cap=("capacity", "first"),
                lev=("level7", "first")).reset_index()
    out["pred_cap"] = out["pred_bmax"] / out["cap"]
    out["pred_rel"] = out["pred_bmax"] / out["lev"]
    daymax = b.groupby(day).pred.max().rename("pred_daymax").reset_index()
    out = out.merge(daymax, on=day)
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


SEEDS = [42, 7, 2024]


def fit(tr, cols, va=None, rounds=None, seed=42, spw=1.0):
    params = dict(PARAMS, seed=seed, scale_pos_weight=spw)
    dtr = lgb.Dataset(tr[cols], tr["y"])
    if rounds is None:
        dva = lgb.Dataset(va[cols], va["y"], reference=dtr)
        return lgb.train(params, dtr, MAX_ROUNDS, valid_sets=[dva],
                         callbacks=[lgb.early_stopping(150, verbose=False)])
    return lgb.train(params, dtr, rounds)


def report(y, p, th):
    pred = p >= th
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), f1=f1_score(y, pred),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), tp=tp, fp=fp, fn=fn, tn=tn)


def main():
    t0 = time.time()
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    folds = fold_masks(d["date"])

    # run 1: with complaints AUC 0.7663 / 0.7993, without 0.7652 / 0.8004 -> complaints dropped.
    new = ["trips1_b", "trips3", "trip_days7", "blocks_since_trip", "off_hours1", "volt7_min"]
    all_cols = [c for c in d.columns if c not in NON_FEAT and c != "complaints"] + ["rate_f", "rate_fb"]
    spw = float(np.sqrt((d["y"] == 0).sum() / (d["y"] == 1).sum()))
    variants = {"v1": ([c for c in all_cols if c not in new], 1.0),
                "new_feats": (all_cols, 1.0),
                "new_feats+spw": (all_cols, spw)}
    res, iters, preds = {}, {}, {}
    for vname, (cols, w) in variants.items():
        for fname, (trm, vam) in folds.items():
            tr = add_rates(d[trm], d[trm])
            va = add_rates(d[vam], d[trm])
            ps = []
            for s in SEEDS:                                     # seed averaging
                m = fit(tr, cols, va, seed=s, spw=w)
                ps.append(m.predict(va[cols], num_iteration=m.best_iteration))
                iters.setdefault(vname, []).append(m.best_iteration)
            p = np.mean(ps, axis=0)
            y = va["y"].values
            th, f1 = best_f1(y, p)
            res[(vname, fname)] = dict(auc=roc_auc_score(y, p), auc_1seed=roc_auc_score(y, ps[0]),
                                       pr_auc=average_precision_score(y, p), best_th=th, best_f1=f1)
            preds[(vname, fname)] = (y, p)
            r = res[(vname, fname)]
            print(f"{vname:14s} {fname}: AUC {r['auc']:.4f} (1 seed {r['auc_1seed']:.4f})  PR-AUC {r['pr_auc']:.4f}"
                  f"  best F1 {f1:.4f} at {th:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # keep a change only if it beats v1 on AUC in both folds
    fl = list(folds)
    ok = {v: all(res[(v, f)]["auc"] > res[("v1", f)]["auc"] for f in fl) for v in variants if v != "v1"}
    cand = [v for v in ok if ok[v]] or ["v1"]
    best = max(cand, key=lambda v: np.mean([res[(v, f)]["auc"] for f in fl]))
    cols, w = variants[best]
    print(f"\nbeats v1 on both folds: {ok}  ->  CHOSEN: {best}")

    # honest cut-off check: choose on one fold, score on the other
    honest = {}
    for a, b in [(fl[0], fl[1]), (fl[1], fl[0])]:
        th_a, _ = best_f1(*preds[(best, a)])
        honest[f"choose_on_{a}_score_on_{b}"] = dict(th=float(th_a), f1=float(f1_score(preds[(best, b)][0], preds[(best, b)][1] >= th_a)))
    print("honest cross-fold F1:", {k: (round(v["th"], 3), round(v["f1"], 4)) for k, v in honest.items()})
    # final cut-off: best F1 on both folds pooled (more data, more stable)
    y_all = np.concatenate([preds[(best, f)][0] for f in fl])
    p_all = np.concatenate([preds[(best, f)][1] for f in fl])
    th, f1_pool = best_f1(y_all, p_all)
    metrics = {f: report(*preds[(best, f)], th) for f in fl}
    print(f"CUT-OFF {th:.3f} (pooled F1 {f1_pool:.4f})")
    for f, mt in metrics.items():
        print(f"  {f}: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in mt.items()))

    rounds = int(np.mean(iters[best]) * 1.1)
    full = add_rates(d, d)
    MODELS.mkdir(parents=True, exist_ok=True)
    files, imp = [], None
    for s in SEEDS:
        final = fit(full, cols, rounds=rounds, seed=s, spw=w)
        fn = f"task_a_s{s}.txt"
        final.save_model(str(MODELS / fn))
        files.append(fn)
        g = pd.Series(final.feature_importance("gain"), index=cols)
        imp = g if imp is None else imp + g
    prior = d["y"].mean()
    rates = full.groupby(["feeder_id", "block"])[["rate_f", "rate_fb"]].first().reset_index()
    rates.to_parquet(MODELS / "task_a_rates.parquet", index=False)
    imp = imp.sort_values(ascending=False)
    meta = dict(features=cols, files=files, rounds=rounds, params=dict(PARAMS, scale_pos_weight=w),
                threshold=float(th), chosen=best, pooled_f1=float(f1_pool), honest_cross_fold=honest,
                metrics_at_threshold=metrics, prior=float(prior),
                cv={f"{v}|{f}": r for (v, f), r in res.items()},
                top_features=(imp / imp.sum()).round(4).head(15).to_dict())
    (MODELS / "task_a_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    size = sum((MODELS / f).stat().st_size for f in files) / 1e6
    print("top features:", {k: round(v, 3) for k, v in meta["top_features"].items()})
    print(f"saved {files} ({size:.2f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
