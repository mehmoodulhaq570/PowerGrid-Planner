"""Task C: choose the planner safety margin on validation days with the replay simulator.

1. Measure how tight test supply is: ratio r = available_mw / our forecast station demand (test).
2. Validation days (folds A and B): true demand for every hour is rebuilt from the meter
   (partial hours scaled up, pick-up divided out, off hours = same hour on nearby days);
   the forecast is the Task B out-of-fold prediction (the model never saw those days);
   supply = forecast station demand x an r profile sampled from a test station-day.
3. For each margin: plan with the forecast, replay against the true demand, sum the cost.
4. Save the margin with the lowest total cost to experiments/sub4_retrain/models/task_c.json.

Run: python src/tune_c.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, FOLDS, PROC, RETRAIN, SUB4, features_b, test_panel  # noqa: E402
from planner import plan_station  # noqa: E402
from predict import ROOT, load_b, predict_b  # noqa: E402
from replay import replay_station  # noqa: E402

# run 1 (spread 0): margins 0..0.30 tried, best 0.08 on both folds; outside 0.02-0.15 clearly worse.
MARGINS = [0.04, 0.06, 0.08, 0.10, 0.12]
SPREADS = [0.0, 0.5, 1.0, 2.0, 4.0]
rng = np.random.default_rng(42)
MODELS = RETRAIN


def test_ratios(feeders, cal):
    res = {k: pd.read_parquet(PROC / "test" / f"{k}.parquet")
           for k in ["meter", "weather", "trips", "task_a", "task_b", "station_supply"]}
    p = test_panel(res, feeders)
    fb = features_b(p, feeders, cal)
    fb["pred"] = predict_b(fb, load_b(RETRAIN if (RETRAIN / "task_b_meta.json").exists() else SUB4))
    st = fb.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id").groupby(
        ["window_id", "grid_station", "hour"])["pred"].sum().reset_index()
    st = st.merge(res["station_supply"], on=["window_id", "grid_station", "hour"])
    st["r"] = st["available_mw"] / st["pred"]
    return st


def truth_table(feeders):
    m = pd.read_parquet(PROC / "train" / "meter.parquet")
    t = m["load_mw"].where(m["status"].isin(["ok", "rearranged", "stuck", "outlier"]))
    on = 1 - m["off_min"] / 60
    part = (m["status"] == "partial") & (on >= 0.3) & (m["load_mw"] > 0)
    t = t.where(~part, m["load_mw"] / on)
    pk = m["status"] == "pickup"
    t = t.where(~pk, m["load_mw"] / (1 + 0.12 * m["k_before"].clip(upper=3)))
    m["truth"] = t
    # off / missing hours: same feeder, same hour, median over +-3 days
    piv = m.pivot_table(index=["feeder_id", "hour"], columns="date", values="truth", dropna=False)
    med = piv.T.rolling(7, center=True, min_periods=1).median().T.stack().rename("nb").reset_index()
    m = m.merge(med, on=["feeder_id", "hour", "date"], how="left")
    m["truth"] = m["truth"].fillna(m["nb"])
    return m[["feeder_id", "date", "hour", "truth"]]


def main():
    t0 = time.time()
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")
    st = test_ratios(feeders, cal)
    q = st["r"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_dict()
    print("test supply / forecast station demand, quantiles:", q)
    print("share of test station-hours where supply < forecast:", round((st["r"] < 1).mean(), 3))
    print("by hour (median r):", st.groupby("hour")["r"].median().round(2).to_dict())
    profiles = {gs: [g.sort_values("hour")["r"].values for _, g in d.groupby("window_id")]
                for gs, d in st.groupby("grid_station")}

    tr = truth_table(feeders)
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet", columns=["date", "feeder_id", "hour", "med7"])
    v = oof.merge(fb, on=["date", "feeder_id", "hour"]).merge(tr, on=["date", "feeder_id", "hour"], how="left")
    v["pred"] = v["pred_oof"].fillna(v["med7"])
    v["truth"] = v["truth"].fillna(v["pred"])
    v = v.merge(feeders[["feeder_id", "grid_station", "priority_weight", "critical"]], on="feeder_id")
    in_fold = np.zeros(len(v), bool)
    for _, ((a, b), _) in FOLDS.items():
        in_fold |= v["date"].between(a, b).values
    v = v[in_fold & v["pred"].notna()]
    v = v[~((v["feeder_id"] == "F40") & (v["date"] < "2026-02-01"))]   # F40 did not exist yet

    cases = []
    for (d, gs), g in v.groupby(["date", "grid_station"]):
        g = g.sort_values(["feeder_id", "hour"])
        fl = g["feeder_id"].unique()
        if len(g) != len(fl) * 24:
            continue
        P = g["pred"].values.reshape(len(fl), 24)
        T = g["truth"].values.reshape(len(fl), 24)
        fw = g.groupby("feeder_id")[["priority_weight", "critical"]].first().loc[fl]
        prof = profiles[gs][rng.integers(len(profiles[gs]))]
        cases.append(dict(date=d, fold="A" if d < pd.Timestamp("2026-01-01") else "B", P=P, T=T,
                          A=P.sum(0) * prof, w=fw["priority_weight"].values, c=fw["critical"].values))
    print(f"validation station-days: {len(cases)}  ({time.time() - t0:.0f}s)")

    rows = []
    for c in cases:
        base = replay_station(c["T"], np.zeros_like(c["T"]), c["A"], c["w"], c["c"])
        oracle = replay_station(c["T"], plan_station(c["T"], c["A"], c["w"], c["c"], 0.0), c["A"], c["w"], c["c"])
        r = dict(fold=c["fold"], no_shed=base, oracle=oracle)
        for mg in MARGINS:
            for sp in SPREADS:
                r[(mg, sp)] = replay_station(c["T"], plan_station(c["P"], c["A"], c["w"], c["c"], mg, sp),
                                             c["A"], c["w"], c["c"])
        rows.append(r)
    res = pd.DataFrame(rows)
    tab = res.groupby("fold").sum(numeric_only=True).T
    tab["total"] = tab.sum(1)
    grid = tab.drop(index=["no_shed", "oracle"])
    print("\ntotal cost (rows: margin, columns: spread), lower is better:")
    print(pd.Series(grid["total"].values, index=pd.MultiIndex.from_tuples(grid.index)).unstack().round(0).to_string())
    # best margin with spread 0 (run-1 planner) vs best overall; spread kept only if better on both folds
    no_sp = grid[[i[1] == 0.0 for i in grid.index]]
    b0 = no_sp["total"].idxmin()
    b1 = grid["total"].idxmin()
    if b1 != b0 and not all(grid.loc[[b1], f].values[0] < grid.loc[[b0], f].values[0] for f in ["A", "B"]):
        b1 = b0
    margin, spread = float(b1[0]), float(b1[1])
    best_cost = float(grid.loc[[b1], "total"].values[0])
    print(f"\nspread 0 best: margin {b0[0]} cost {no_sp['total'].min():.0f}")
    print(f"CHOSEN margin {margin}, spread {spread}: cost {best_cost:.0f} (A {grid.loc[[b1], 'A'].values[0]:.0f}, "
          f"B {grid.loc[[b1], 'B'].values[0]:.0f}) vs no-shed {tab.loc['no_shed', 'total']:.0f}, "
          f"perfect-forecast plan {tab.loc['oracle', 'total']:.0f}  ({time.time() - t0:.0f}s)")

    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "task_c.json").write_text(json.dumps(dict(
        margin=margin, spread=spread, cost=best_cost,
        costs={f"{k[0]}|{k[1]}": float(x) for k, x in grid["total"].items()},
        no_shed=float(tab.loc["no_shed", "total"]), oracle=float(tab.loc["oracle", "total"]),
        best_spread0=dict(margin=float(b0[0]), cost=float(no_sp["total"].min())),
        test_supply_ratio_quantiles=q, station_days=len(cases)), indent=2))
    for name in ["feeders.csv", "calendar.csv"]:          # keep a copy with the models for new folders
        shutil.copy(ROOT / "dataset" / "raw" / name, MODELS / name)
    print(f"saved {MODELS / 'task_c.json'}")


if __name__ == "__main__":
    main()
