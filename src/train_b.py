"""Task B: demand forecast (LightGBM regression).

Compares target versions on both validation folds, trains the final model on all data,
and makes out-of-fold (OOF) predictions for every training row (used by Task A and Task C).

Run: python src/train_b.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, fold_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
NON_FEAT = {"window_id", "date", "feeder_id", "y", "feeder_idx"}
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbose=-1, num_threads=0, seed=42)
MAX_ROUNDS = 2000


def feature_cols(df: pd.DataFrame, with_feeder: bool) -> list[str]:
    cols = [c for c in df.columns if c not in NON_FEAT]
    return cols + (["feeder_idx"] if with_feeder else [])


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["feeder_idx"] = df["feeder_id"].str[1:].astype(int)
    return df


def to_target(df, kind):
    return df["y"] / df["level7"] if kind == "relative" else df["y"]


def from_target(df, pred, kind):
    return pred * df["level7"].values if kind == "relative" else pred


def fit(tr, va, cols, kind, rounds=None):
    dtr = lgb.Dataset(tr[cols], to_target(tr, kind), categorical_feature=["feeder_idx"] if "feeder_idx" in cols else "auto")
    if rounds is None:
        dva = lgb.Dataset(va[cols], to_target(va, kind), reference=dtr)
        m = lgb.train(PARAMS, dtr, MAX_ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        m = lgb.train(PARAMS, dtr, rounds)
    return m


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    t0 = time.time()
    df = prep(pd.read_parquet(FEAT / "train_b.parquet"))
    d = df[df["y"].notna() & df["level7"].notna()].reset_index(drop=True)
    folds = fold_masks(d["date"])

    # ---- 1. compare variants on both folds
    # first run: raw A 0.3455 / B 0.4379, relative A 0.3442 / B 0.4400 -> equal, raw is 2x faster.
    # Now: raw without feeder id vs raw with feeder id as a category.
    variants = {"raw": ("raw", False), "raw+feeder": ("raw", True)}
    results, best_iters = {}, {}
    for vname, (kind, wf) in variants.items():
        cols = feature_cols(d, wf)
        for fname, (trm, vam) in folds.items():
            tr, va = d[trm], d[vam]
            m = fit(tr, va, cols, kind)
            p = np.clip(from_target(va, m.predict(va[cols], num_iteration=m.best_iteration), kind), 0, None)
            results[(vname, fname)] = (rmse(va["y"], p), r2(va["y"], p), m.best_iteration)
            best_iters.setdefault(vname, []).append(m.best_iteration)
            print(f"{vname:16s} {fname}: RMSE {results[(vname, fname)][0]:.4f}  R2 {results[(vname, fname)][1]:.4f}"
                  f"  iters {m.best_iteration}  ({time.time() - t0:.0f}s)")
    base = {f: rmse(d[m_]["y"], d[m_]["lag7"]) for f, (_, m_) in folds.items()}
    print("baseline lag7:", {k: round(v, 4) for k, v in base.items()})

    # pick the variant with the best mean RMSE over the two folds
    score = {v: np.mean([results[(v, f)][0] for f in folds]) for v in variants}
    best = min(score, key=score.get)
    kind, wf = variants[best]
    cols = feature_cols(d, wf)
    rounds = int(np.mean(best_iters[best]) * 1.1)
    print(f"\nBEST: {best}  mean RMSE {score[best]:.4f}  -> final rounds {rounds}")

    # ---- 2. out-of-fold predictions for every training row (5 time blocks, 7-day gap)
    dates = np.sort(df["date"].unique())
    blocks = np.array_split(dates, 5)
    df["pred_oof"] = np.nan
    for b in blocks:
        lo, hi = pd.Timestamp(b[0]), pd.Timestamp(b[-1])
        gap = pd.Timedelta(days=7)
        trm = d["date"].lt(lo - gap) | d["date"].gt(hi + gap)
        m = fit(d[trm], None, cols, kind, rounds)
        rows = df["date"].between(lo, hi) & df["level7"].notna()
        df.loc[rows, "pred_oof"] = np.clip(from_target(df[rows], m.predict(df.loc[rows, cols]), kind), 0, None)
    ok = df["y"].notna() & df["pred_oof"].notna()
    print(f"OOF over all train: RMSE {rmse(df.loc[ok, 'y'], df.loc[ok, 'pred_oof']):.4f}  ({time.time() - t0:.0f}s)")
    df[["date", "feeder_id", "hour", "y", "pred_oof"]].to_parquet(FEAT / "train_b_oof.parquet", index=False)

    # ---- 3. final model on all data
    final = fit(d, None, cols, kind, rounds)
    MODELS.mkdir(exist_ok=True)
    final.save_model(str(MODELS / "task_b.txt"))
    imp = pd.Series(final.feature_importance("gain"), index=cols).sort_values(ascending=False)
    meta = dict(target=kind, features=cols, rounds=rounds, params=PARAMS,
                cv={f"{v}|{f}": {"rmse": r[0], "r2": r[1], "iters": r[2]} for (v, f), r in results.items()},
                baseline_lag7=base, chosen=best, train_rows=len(d),
                top_features=(imp / imp.sum()).round(4).head(15).to_dict())
    (MODELS / "task_b_meta.json").write_text(json.dumps(meta, indent=2))
    print("top features:", {k: round(v, 3) for k, v in meta["top_features"].items()})
    print(f"saved models/task_b.txt ({(MODELS / 'task_b.txt').stat().st_size / 1e6:.1f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
