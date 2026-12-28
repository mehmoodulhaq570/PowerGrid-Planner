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
from features import FEAT, RETRAIN, fold_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = RETRAIN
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


def save_profile(d: pd.DataFrame, out_dir: Path) -> None:
    """Typical demand per feeder x month x hour (median of trusted hours). Fallback for feeders
    with no usable history in a window. Months a feeder has no data for use its all-year median."""
    t = d.assign(month=pd.to_datetime(d["date"]).dt.month)
    mh = t.groupby(["feeder_id", "month", "hour"])["y"].median().rename("typical").reset_index()
    h = t.groupby(["feeder_id", "hour"])["y"].median().rename("h_med").reset_index()
    full = pd.MultiIndex.from_product([t["feeder_id"].unique(), range(1, 13), range(24)],
                                      names=["feeder_id", "month", "hour"]).to_frame(index=False)
    full = full.merge(mh, how="left").merge(h, how="left")
    full["typical"] = full["typical"].fillna(full["h_med"])
    full.drop(columns="h_med").to_parquet(out_dir / "feeder_profile.parquet", index=False)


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
    # run 1: raw A 0.3455 / B 0.4379, relative A 0.3442 / B 0.4400 (both with feeder id).
    # run 2: raw without feeder id 0.3479 / 0.4443 -> feeder id kept.
    # run 3 (improvement round): blend of raw + relative, kept only if better on both folds.
    variants = {"raw": ("raw", True), "relative": ("relative", True)}
    results, best_iters, fold_pred = {}, {}, {}
    cols = feature_cols(d, True)
    for vname, (kind, _) in variants.items():
        for fname, (trm, vam) in folds.items():
            tr, va = d[trm], d[vam]
            m = fit(tr, va, cols, kind)
            p = np.clip(from_target(va, m.predict(va[cols], num_iteration=m.best_iteration), kind), 0, None)
            fold_pred[(vname, fname)] = p
            results[(vname, fname)] = (rmse(va["y"], p), r2(va["y"], p), m.best_iteration)
            best_iters.setdefault(vname, []).append(m.best_iteration)
            print(f"{vname:10s} {fname}: RMSE {results[(vname, fname)][0]:.4f}  R2 {results[(vname, fname)][1]:.4f}"
                  f"  iters {m.best_iteration}  ({time.time() - t0:.0f}s)", flush=True)
    for fname, (_, vam) in folds.items():
        p = (fold_pred[("raw", fname)] + fold_pred[("relative", fname)]) / 2
        results[("blend", fname)] = (rmse(d[vam]["y"], p), r2(d[vam]["y"], p), 0)
        print(f"blend      {fname}: RMSE {results[('blend', fname)][0]:.4f}  R2 {results[('blend', fname)][1]:.4f}")
    base = {f: rmse(d[m_]["y"], d[m_]["lag7"]) for f, (_, m_) in folds.items()}
    print("baseline lag7:", {k: round(v, 4) for k, v in base.items()})

    # blend only if it beats each single model on both folds
    blend_wins = all(results[("blend", f)][0] < min(results[(v, f)][0] for v in variants) for f in folds)
    if blend_wins:
        members = list(variants)
    else:
        score = {v: np.mean([results[(v, f)][0] for f in folds]) for v in variants}
        members = [min(score, key=score.get)]
    rounds = {v: int(np.mean(best_iters[v]) * 1.1) for v in members}
    print(f"\nCHOSEN members: {members}  rounds {rounds}", flush=True)

    # ---- 2. out-of-fold predictions for every training row (5 time blocks, 7-day gap)
    dates = np.sort(df["date"].unique())
    blocks = np.array_split(dates, 5)
    df["pred_oof"] = np.nan
    for b in blocks:
        lo, hi = pd.Timestamp(b[0]), pd.Timestamp(b[-1])
        gap = pd.Timedelta(days=7)
        trm = d["date"].lt(lo - gap) | d["date"].gt(hi + gap)
        rows = df["date"].between(lo, hi) & df["level7"].notna()
        ps = []
        for v in members:
            kind = variants[v][0]
            m = fit(d[trm], None, cols, kind, rounds[v])
            ps.append(np.clip(from_target(df[rows], m.predict(df.loc[rows, cols]), kind), 0, None))
        df.loc[rows, "pred_oof"] = np.mean(ps, axis=0)
        print(f"  OOF block {lo.date()}..{hi.date()} done ({time.time() - t0:.0f}s)", flush=True)
    ok = df["y"].notna() & df["pred_oof"].notna()
    print(f"OOF over all train: RMSE {rmse(df.loc[ok, 'y'], df.loc[ok, 'pred_oof']):.4f}  ({time.time() - t0:.0f}s)")
    df[["date", "feeder_id", "hour", "y", "pred_oof"]].to_parquet(FEAT / "train_b_oof.parquet", index=False)

    # ---- 3. final models on all data
    MODELS.mkdir(parents=True, exist_ok=True)
    mem_meta, imp = [], None
    for v in members:
        kind = variants[v][0]
        final = fit(d, None, cols, kind, rounds[v])
        fn = f"task_b_{v}.txt"
        final.save_model(str(MODELS / fn))
        mem_meta.append(dict(name=v, target=kind, file=fn, rounds=rounds[v]))
        g = pd.Series(final.feature_importance("gain"), index=cols)
        imp = g if imp is None else imp + g
    imp = imp.sort_values(ascending=False)
    meta = dict(members=mem_meta, features=cols, params=PARAMS,
                cv={f"{v}|{f}": {"rmse": r[0], "r2": r[1], "iters": r[2]} for (v, f), r in results.items()},
                baseline_lag7=base, train_rows=len(d),
                top_features=(imp / imp.sum()).round(4).head(15).to_dict())
    (MODELS / "task_b_meta.json").write_text(json.dumps(meta, indent=2))
    save_profile(d, MODELS)
    size = sum((MODELS / m_["file"]).stat().st_size for m_ in mem_meta) / 1e6
    print("top features:", {k: round(v, 3) for k, v in meta["top_features"].items()})
    print(f"saved {[m_['file'] for m_ in mem_meta]} ({size:.1f} MB)  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
