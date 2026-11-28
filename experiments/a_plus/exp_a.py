"""Task A improvement experiments (a_plus). Baseline = Sub #2 setup (new_feats, 3 seeds).

Each variant is scored on both folds. Keep a change only if AUC is better on BOTH folds.
Also checks F1 cut-off strategies with an honest cross-fold test (choose on one fold, score on the other).
Run: python exp_a.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import FEAT, fold_masks  # noqa: E402
from train_a import PARAMS, SEEDS, MAX_ROUNDS, add_rates, best_f1, block_pred_features  # noqa: E402

META = json.loads((HERE.parents[1] / "models" / "task_a_meta.json").read_text())
BASE = META["features"]


def load():
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    d["fid"] = d["feeder_id"].str[1:].astype(int)
    return d


def add_wx_rates(df, tr, k=100):
    """Feeder weather sensitivity, target-encoded on train rows only: trip rate per feeder in
    rainy / windy / hot blocks. Plus the lift vs the feeder's normal rate."""
    prior = tr["y"].mean()
    out = df.copy()
    conds = {"rain": lambda x: x["w_rain_bsum"] > 0.5,
             "wind": lambda x: x["w_wind_bmax"] > tr["w_wind_bmax"].quantile(0.8),
             "hot": lambda x: x["w_temp_bmax"] > tr["w_temp_bmax"].quantile(0.8)}
    for name, c in conds.items():
        sub = tr[c(tr)]
        g = sub.groupby("feeder_id")["y"].agg(["sum", "count"])
        r = ((g["sum"] + prior * k) / (g["count"] + k)).rename(f"rate_{name}")
        out = out.drop(columns=[f"rate_{name}"], errors="ignore").merge(r, left_on="feeder_id", right_index=True, how="left")
        out[f"rate_{name}"] = out[f"rate_{name}"].fillna(prior)
        # rate that applies to this row: conditional rate if the condition holds, else normal rate
        out[f"rate_{name}_now"] = np.where(c(out), out[f"rate_{name}"], out["rate_f"])
    return out


def fit_pred(tr, va, cols, params, cat=None):
    ps, its = [], []
    for s in SEEDS:
        p = dict(params, seed=s)
        dtr = lgb.Dataset(tr[cols], tr["y"], categorical_feature=cat or "auto")
        dva = lgb.Dataset(va[cols], va["y"], reference=dtr)
        m = lgb.train(p, dtr, MAX_ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
        ps.append(m.predict(va[cols], num_iteration=m.best_iteration))
        its.append(m.best_iteration)
    return np.mean(ps, axis=0), its


def logit_pred(tr, va, cols):
    sc = StandardScaler().fit(tr[cols].fillna(0))
    lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(tr[cols].fillna(0)), tr["y"])
    return lr.predict_proba(sc.transform(va[cols].fillna(0)))[:, 1]


def rank01(p):
    return pd.Series(p).rank(pct=True).values


def main():
    t0 = time.time()
    d = load()
    folds = fold_masks(d["date"])
    fl = list(folds)
    wx = ["rate_rain", "rate_wind", "rate_hot", "rate_rain_now", "rate_wind_now", "rate_hot_now"]
    res, preds = {}, {}
    for fname, (trm, vam) in folds.items():
        tr = add_wx_rates(add_rates(d[trm], d[trm]), add_rates(d[trm], d[trm]))
        va = add_wx_rates(add_rates(d[vam], d[trm]), add_rates(d[trm], d[trm]))
        y = va["y"].values
        runs = {}
        runs["base"], _ = fit_pred(tr, va, BASE, PARAMS)
        runs["+fid_cat"], _ = fit_pred(tr, va, BASE + ["fid"], PARAMS, cat=["fid"])
        runs["+wx_rates"], _ = fit_pred(tr, va, BASE + wx, PARAMS)
        runs["slow_lr"], _ = fit_pred(tr, va, BASE, dict(PARAMS, learning_rate=0.015, num_leaves=7, min_data_in_leaf=300))
        lr = logit_pred(tr, va, BASE)
        runs["logit"] = lr
        for w in (0.2, 0.35):
            runs[f"blend_logit{w}"] = (1 - w) * rank01(runs["base"]) + w * rank01(lr)
        runs["blend_slow"] = 0.5 * rank01(runs["base"]) + 0.5 * rank01(runs["slow_lr"])
        for k, p in runs.items():
            res[(k, fname)] = roc_auc_score(y, p)
            preds[(k, fname)] = (y, p, va["block"].values, va["window_id"].values if "window_id" in va else None)
        print(fname, {k: round(res[(k, fname)], 4) for k in runs}, f"({time.time() - t0:.0f}s)", flush=True)

    names = sorted({k for k, _ in res})
    print("\nAUC vs base (fold A, fold B, both better?)")
    for k in names:
        da, db = (res[(k, f)] - res[("base", f)] for f in fl)
        print(f"  {k:16s} {res[(k, fl[0])]:.4f} {res[(k, fl[1])]:.4f}  diff {da:+.4f} {db:+.4f}  {'YES' if da > 0 and db > 0 else 'no'}")

    # F1 cut-off strategies on the base model (only probability models, not rank blends)
    print("\nHonest F1 (choose on one fold, score on the other):")
    y0, p0, b0, _ = preds[("base", fl[0])]
    y1, p1, b1, _ = preds[("base", fl[1])]
    for name, (ya, pa, ba), (yb, pb, bb) in [("A->B", (y0, p0, b0), (y1, p1, b1)), ("B->A", (y1, p1, b1), (y0, p0, b0))]:
        th, _ = best_f1(ya, pa)
        g = f1_score(yb, pb >= th)
        # per-block cut-off
        flag = np.zeros(len(pb), bool)
        for blk in range(4):
            t, _ = best_f1(ya[ba == blk], pa[ba == blk])
            flag[bb == blk] = pb[bb == blk] >= t
        pbk = f1_score(yb, flag)
        # top-fraction rule: flag the same share of rows as chosen on the source fold
        q = (pa >= th).mean()
        tq = np.quantile(pb, 1 - q)
        fq = f1_score(yb, pb >= tq)
        print(f"  {name}: global {g:.4f} (th {th:.3f})  per-block {pbk:.4f}  top-share {fq:.4f} (share {q:.3f})")


if __name__ == "__main__":
    main()
