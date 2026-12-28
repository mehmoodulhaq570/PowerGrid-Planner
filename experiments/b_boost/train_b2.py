"""Train the boosted Task B model.

    python experiments/b_boost/train_b2.py                       final models on all days     -> models/
    python experiments/b_boost/train_b2.py --period JulOct2025   without a held-out period    -> heldout/models_<period>/
    python experiments/b_boost/train_b2.py --folds               scores on both time folds (same as held-out periods)
    python experiments/b_boost/train_b2.py --oof                 out-of-fold forecast of every training row
    --out DIR changes the output folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]
import weather_filter as wf  # noqa: E402
from features import PROC, fold_masks  # noqa: E402
from features_b2 import features, repair, train_windows  # noqa: E402
from normal_model import CATS, NormalModel, normal_table, rebuild  # noqa: E402
from predict_b2 import CARRY, apply_model, load, tree_arrays, tree_predict  # noqa: E402

PERIODS = {"JulOct2025": ("2025-06-23", "2025-11-08"), "MayJun2026": ("2026-04-23", "2026-12-31")}   # same as src/backtest.py
FOLD_PERIOD = {"A_JulOct2025": "JulOct2025", "B_MayJun2026": "MayJun2026"}
TREE_FEATURES = ["hour", "cat", "feeder_idx", "base", "use", "sun", "r_near", "r_last", "r_last3", "r_day1", "r_sd", "sol",
                 *[f"w_{v}" for v in ("temp_c", "humidity", "cloud_pct", "wind_kmh", "rain_mm")], "w_tmax",
                 "dow", "doy", "holiday", "ramadan"]
TREE = dict(iterations=200, learning_rate=0.05, depth=5, l2_leaf_reg=20, thread_count=2, verbose=0, random_seed=0, allow_writing_files=False)


def data():
    return dict(feeders=pd.read_parquet(PROC / "feeders.parquet"), cal=pd.read_parquet(PROC / "calendar.parquet"),
                meter=pd.read_parquet(PROC / "train" / "meter.parquet"), weather=pd.read_parquet(PROC / "train" / "weather.parquet"))


def train(D: dict, keep, out: Path, log=print) -> pd.DataFrame:
    """Train on days where keep(dates) is True, save to `out`. Returns the feature table of all days with the forecast.
    Nothing from days outside `keep` goes into the saved model. The returned rows of those days are a fair test."""
    import catboost as cb
    t0 = time.time()
    fe, cal, w = D["feeders"], D["cal"], D["weather"]
    cats = fe["category"].map(CATS).values
    d = normal_table(rebuild(D["meter"]), w, fe, cal)
    M = NormalModel.fit(d[keep(d["date"])], cats, steps=1000)                # first pass: only to find unlogged outages
    d = normal_table(repair(D["meter"], w, cal, fe, M), w, fe, cal)
    M = NormalModel.fit(d[keep(d["date"])], cats, steps=1500)
    tab = repair(D["meter"], w, cal, fe, M)
    p = train_windows(tab, w, cal, fe)
    fb = features(p, M, fe)
    e = (fb["y_clean"] - fb["base"]) / fb["use"]
    ok = keep(fb["date"]) & (fb["n_hist"] > 24) & e.abs().lt(0.3)
    tr, e = fb[ok], e[ok]
    # last-hours error carried into the target day, one small regression per hour
    carry, X = np.zeros((24, len(CARRY))), np.nan_to_num(tr[CARRY].values)
    wt = tr["use"].values ** 2
    for h in range(24):
        k = tr["hour"].values == h
        A = X[k] * wt[k, None]
        carry[h] = np.linalg.solve(A.T @ X[k] + 1e-6 * wt[k].sum() * np.eye(len(CARRY)), A.T @ e.values[k])
    e2 = e.values - (X * carry[tr["hour"].values]).sum(1)
    m = cb.CatBoostRegressor(**TREE).fit(tr[TREE_FEATURES], e2, sample_weight=wt / wt.mean())
    out.mkdir(parents=True, exist_ok=True)
    m.save_model(str(out / "_tree.json"), format="json")
    trees = tree_arrays(json.loads((out / "_tree.json").read_text()))
    (out / "_tree.json").unlink()
    assert np.allclose(tree_predict(tr[TREE_FEATURES].values[:5000], trees), m.predict(tr[TREE_FEATURES][:5000]), atol=1e-6)
    np.savez_compressed(out / "correction.npz", carry=carry, **trees, **wf.learn(p.W[np.asarray(keep(pd.Series(p.date)))]))
    M.save(out / "normal_model.npz")
    (out / "meta.json").write_text(json.dumps(dict(
        feeders=fe["feeder_id"].tolist(), tree_features=TREE_FEATURES, train_rows=int(len(d[keep(d["date"])])),
        unlogged_half_hours=int(tab["unlogged"].sum()), first_day=str(tr["date"].min().date()), last_day=str(tr["date"].max().date())), indent=2))
    fb["pred"] = apply_model(fb, load(out))
    log(f"  trained in {time.time() - t0:.0f}s -> {out}")
    return fb


def without(lo, hi):
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    return lambda d: (d < lo) | (d > hi)


def rmse(y, p):
    k = np.isfinite(y) & np.isfinite(p)
    return float(np.sqrt(np.mean((np.asarray(y)[k] - np.asarray(p)[k]) ** 2)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=list(PERIODS))
    a.add_argument("--folds", action="store_true")
    a.add_argument("--oof", action="store_true")
    a.add_argument("--blocks", default="0,1,2,3,4", help="which of the 5 OOF time blocks to run")
    a.add_argument("--out")
    a = a.parse_args()
    D = data()
    if a.oof:
        dates = np.sort(D["meter"]["date"].unique())[7:]
        parts = []
        for i, b in enumerate(np.array_split(dates, 5)):
            if str(i) not in a.blocks.split(","):
                continue
            lo, hi, gap = pd.Timestamp(b[0]), pd.Timestamp(b[-1]), pd.Timedelta(days=7)
            fb = train(D, without(lo - gap, hi + gap), HERE / "heldout" / f"oof_{i}")
            fb = fb[fb["date"].between(lo, hi)]
            fb["pred_oof"] = fb["pred"].where(fb["n_hist"] > 0)               # empty when the feeder has no history, like src
            parts.append(fb[["date", "feeder_id", "hour", "y", "pred_oof", "y_clean", "y_full"]])
            print(f"  OOF {lo.date()}..{hi.date()} rmse y {rmse(fb['y'], fb['pred_oof']):.4f} clean {rmse(fb['y_clean'], fb['pred_oof']):.4f}", flush=True)
        o = pd.concat(parts).sort_values(["date", "feeder_id", "hour"]).reset_index(drop=True)
        o.to_parquet(Path(a.out) if a.out else HERE / "train_b_oof.parquet", index=False)
        print(f"OOF all: rmse y {rmse(o['y'], o['pred_oof']):.4f} clean {rmse(o['y_clean'], o['pred_oof']):.4f}")
    elif a.folds or a.period:
        for f, per in FOLD_PERIOD.items():
            if a.period and per != a.period:
                continue
            fb = train(D, without(*PERIODS[per]), Path(a.out) if a.out else HERE / "heldout" / f"models_{per}")
            v = fb[fold_masks(fb["date"])[f][1]]
            print(f"{f}: RMSE original target {rmse(v['y'], v['pred']):.4f} | clean hours {rmse(v['y_clean'], v['pred']):.4f}"
                  f" | all rebuilt hours {rmse(v['y_full'], v['pred']):.4f} | formula only {rmse(v['y'], v['base']):.4f}", flush=True)
    else:
        train(D, lambda d: d.notna(), Path(a.out) if a.out else HERE / "models")


if __name__ == "__main__":
    main()
