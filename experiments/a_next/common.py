"""Shared pieces for experiments/a_next: data frames, folds, scores, paired bootstrap by date.

Everything takes the out-of-fold Task B file as a parameter, so a new demand forecast can be plugged in."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_a_hourly as ah  # noqa: E402
from features import FEAT, fold_masks  # noqa: E402
from train_a import add_rates, best_f1  # noqa: E402

OOF = FEAT / "train_b_oof.parquet"
KB = ["date", "feeder_id", "block"]


def load(oof=OOF):
    """d: feeder x day x block rows with label y. h: feeder x day x hour rows with label yh (trip starts)."""
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet").merge(
        pd.read_parquet(oof)[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    return d, ah.labels(ah.hourly_frame(fb, d, fb["pred_oof"].values))


def blocks(d, h, p):
    """hour probabilities -> block probability, in the row order of d."""
    b = d[KB + ["y"]].merge(ah.to_block(h, p), on=KB, how="left")
    return b["trip_prob"].fillna(b["trip_prob"].mean()).values


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def cross_f1(y1, p1, y2, p2):
    """Cut-off chosen on one fold, scored on the other, both ways."""
    return f1_score(y2, p2 >= best_f1(y1, p1)[0]), f1_score(y1, p1 >= best_f1(y2, p2)[0])


def boot_auc(y, p0, p1, dates, n=1000, seed=0):
    """Paired bootstrap over dates: mean and 95% range of AUC(p1) - AUC(p0), share of draws above 0."""
    rng = np.random.default_rng(seed)
    codes, u = pd.factorize(pd.Series(np.asarray(dates)))
    rows = [np.flatnonzero(codes == i) for i in range(len(u))]
    out = []
    for _ in range(n):
        ix = np.concatenate([rows[i] for i in rng.integers(0, len(u), len(u))])
        out.append(roc_auc_score(y[ix], p1[ix]) - roc_auc_score(y[ix], p0[ix]))
    return np.mean(out), np.percentile(out, 2.5), np.percentile(out, 97.5), np.mean(np.array(out) > 0)
