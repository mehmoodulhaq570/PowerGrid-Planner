"""Task A experiment: trip-log history features (cause, outage length, station and city trips).

Compares the submitted Task A setup (sub #2 features + params) with the same setup + new features,
on both validation folds, 3 seeds. Keep only if AUC is better on BOTH folds.
Run: python experiments/a_cause/exp_cause.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import train_a  # noqa: E402
from features import FEAT, fold_masks  # noqa: E402
from train_a import SEEDS, add_rates, block_pred_features  # noqa: E402

CAUSES = ["overload", "equipment", "weather", "unknown"]


def cause_features(rows: pd.DataFrame, trips: pd.DataFrame, feeders: pd.DataFrame) -> pd.DataFrame:
    """rows: date, feeder_id (one per feeder-day). trips: feeder_id, trip_time, cause, hours
    (history only). Returns per feeder-day features from the 7 days before `date`."""
    t = trips.assign(d=trips["trip_time"].dt.normalize(), cause=trips["cause"].fillna("unknown"))
    t = t.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id", how="left")
    days = pd.DataFrame({"date": rows["date"].drop_duplicates().sort_values()})
    out = []
    for lag in range(1, 8):
        x = t.assign(date=t["d"] + pd.Timedelta(days=lag), lag=lag)
        out.append(x)
    h = pd.concat(out)                                         # each trip copied to the 7 days it is history for
    h = h[h["date"].isin(days["date"])]
    f = h.groupby(["date", "feeder_id"]).agg(out_h7=("hours", "sum"), out_max7=("hours", "max")).reset_index()
    for c in CAUSES:
        f = f.merge(h[h["cause"] == c].groupby(["date", "feeder_id"]).size().rename(f"{c[:3]}7").reset_index(),
                    on=["date", "feeder_id"], how="left")
    # station: trips on the same station over 7 days; city: trips yesterday (storms come in runs)
    gs = h.groupby(["date", "grid_station"]).size().rename("gs_trips7").reset_index()
    y1 = h[h["lag"] == 1]
    city = y1.groupby("date").agg(city_trips1=("feeder_id", "size"),
                                  city_wea1=("cause", lambda s: (s == "weather").sum())).reset_index()
    r = rows[["date", "feeder_id"]].drop_duplicates().merge(feeders[["feeder_id", "grid_station"]], on="feeder_id")
    r = r.merge(f, on=["date", "feeder_id"], how="left").merge(gs, on=["date", "grid_station"], how="left")
    r = r.merge(city, on="date", how="left").drop(columns="grid_station")
    return r.fillna(0)


NEW = ["out_h7", "out_max7", "ove7", "equ7", "wea7", "unk7", "gs_trips7", "city_trips1", "city_wea1"]


def main():
    t0 = time.time()
    meta = json.loads((ROOT / "models" / "task_a_meta.json").read_text())     # submission #2
    base_cols = meta["features"]
    params = {k: v for k, v in meta["params"].items() if k != "scale_pos_weight"}
    train_a.PARAMS = dict(params, verbose=-1, num_threads=0)

    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet")
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = fb.merge(oof[["date", "feeder_id", "hour", "pred_oof"]], on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    trips = pd.read_parquet(ROOT / "dataset" / "processed" / "train" / "trips.parquet")
    feeders = pd.read_csv(ROOT / "models" / "feeders.csv")
    fa["date"] = pd.to_datetime(fa["date"])
    fa = fa.merge(cause_features(fa, trips, feeders), on=["date", "feeder_id"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    print("new feature means:", d[NEW].mean().round(3).to_dict(), flush=True)
    folds = fold_masks(d["date"])

    variants = {"sub2": base_cols, "sub2+cause": base_cols + NEW,
                "sub2+cause_only": base_cols + ["ove7", "equ7", "wea7", "unk7"],
                "sub2+city_gs": base_cols + ["gs_trips7", "city_trips1", "city_wea1"]}
    res = {}
    for v, cols in variants.items():
        for fn, (trm, vam) in folds.items():
            tr, va = add_rates(d[trm], d[trm]), add_rates(d[vam], d[trm])
            ps = [m.predict(va[cols], num_iteration=m.best_iteration)
                  for m in (train_a.fit(tr, cols, va, seed=s) for s in SEEDS)]
            res[(v, fn)] = roc_auc_score(va["y"], np.mean(ps, axis=0))
            print(f"{v:16s} {fn}: AUC {res[(v, fn)]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    fl = list(folds)
    print("\nbetter than sub2 on BOTH folds:")
    for v in variants:
        if v != "sub2":
            gain = [res[(v, f)] - res[("sub2", f)] for f in fl]
            print(f"  {v:16s} gains {gain[0]:+.4f} / {gain[1]:+.4f}  -> {'YES' if min(gain) > 0 else 'no'}")


if __name__ == "__main__":
    main()
