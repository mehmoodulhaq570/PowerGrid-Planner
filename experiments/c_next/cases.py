"""The 920 validation station-days of src/tune_c_risk.py, plus the error pool, cached in a scratch folder.

Same truth, out-of-fold forecast and supply profiles (same rng draws). Nothing in models/ is written.
Each case also carries A_true = true station demand x the same supply profile (how src/make_backtest.py
builds supply), so a change can be checked under both ways of making supply.
"""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tune_c  # noqa: E402
from features import FEAT, FOLDS, PROC  # noqa: E402

B2 = ROOT / "experiments" / "b_boost"
TRUTH = ROOT / "experiments" / "v5" / "truth.parquet"
CACHE = Path(os.environ.get("C_NEXT_CACHE", "/tmp/c_next_cache"))


def build():
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")
    st = tune_c.test_ratios(feeders, cal)
    profiles = {gs: [g.sort_values("hour")["r"].values for _, g in d.groupby("window_id")]
                for gs, d in st.groupby("grid_station")}
    tr = tune_c.truth_table(feeders)
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]]
    fb = pd.read_parquet(FEAT / "train_b.parquet", columns=["date", "feeder_id", "hour", "med7"])
    v = oof.merge(fb, on=["date", "feeder_id", "hour"]).merge(tr, on=["date", "feeder_id", "hour"], how="left")
    v["pred"] = v["pred_oof"].fillna(v["med7"])
    v = v[~((v["feeder_id"] == "F40") & (v["date"] < "2026-02-01"))]
    pool = v[v["pred_oof"].notna() & v["truth"].notna()].assign(resid=lambda x: x["truth"] - x["pred_oof"],
                                                              pred=lambda x: x["pred_oof"])
    pool = pool[["date", "feeder_id", "hour", "resid", "pred"]].reset_index(drop=True)

    v["truth"] = v["truth"].fillna(v["pred"])
    v = v.merge(feeders[["feeder_id", "grid_station", "priority_weight", "critical"]], on="feeder_id")
    in_fold = np.zeros(len(v), bool)
    for _, ((a, b), _) in FOLDS.items():
        in_fold |= v["date"].between(a, b).values
    v = v[in_fold & v["pred"].notna()]
    rng = np.random.default_rng(42)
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
        cases.append(dict(date=d, gs=gs, fl=list(fl), fold="A" if d < pd.Timestamp("2026-01-01") else "B",
                          P=P, T=T, A=P.sum(0) * prof, A_true=T.sum(0) * prof,
                          w=fw["priority_weight"].values.astype(float), c=fw["critical"].values.astype(int)))
    return cases, pool


def ratios_b2(feeders, cal):
    """available_mw / new forecast station demand on the real test inputs (as tune_c.test_ratios)."""
    from predict_b2 import predict_b2
    res = {k: pd.read_parquet(PROC / "test" / f"{k}.parquet")
           for k in ["meter", "weather", "trips", "task_a", "task_b", "station_supply"]}
    f = predict_b2(res, feeders, cal, B2 / "models").merge(feeders[["feeder_id", "grid_station"]], on="feeder_id")
    st = f.groupby(["window_id", "grid_station", "hour"])["demand_mw"].sum().reset_index()
    st = st.merge(res["station_supply"], on=["window_id", "grid_station", "hour"])
    st["r"] = st["available_mw"] / st["demand_mw"]
    return st


def pool_v5(period=None):
    """Error pool of the new forecast: date, feeder_id, hour, resid = true - out-of-fold forecast, pred = that forecast.
    truth.parquet is complete, so no hour counts as zero error. F12 and F40 before the split (2026-02-01) have no
    comparable forecast and stay out. period (from, to): days to leave out (held-out checks)."""
    key = ["date", "feeder_id", "hour"]
    v = pd.read_parquet(B2 / "train_b_oof.parquet")[key + ["pred_oof"]].merge(pd.read_parquet(TRUTH), on=key)
    v = v[v["pred_oof"].notna() & ~(v["feeder_id"].isin(["F12", "F40"]) & (v["date"] < "2026-02-01"))]
    if period:
        v = v[~v["date"].between(*period)]
    v["resid"] = (v["true"] - v["pred_oof"]).astype("float32")
    return v.rename(columns=dict(pred_oof="pred")).astype({"pred": "float32"})[key + ["resid", "pred"]].reset_index(drop=True)


def build_v5():
    """New basis: forecast of experiments/b_boost (out-of-fold), true demand of experiments/v5/truth.parquet,
    supply = TRUE station demand x a ratio profile (available_mw / new forecast) of the real test.
    GS2 days before 2026-02-01 are played without F12 and F40 (no comparable forecast)."""
    key = ["date", "feeder_id", "hour"]
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    st = ratios_b2(feeders, pd.read_parquet(PROC / "calendar.parquet"))
    print("supply / new forecast on the test, quantiles:", st["r"].quantile([.05, .25, .5, .75, .95]).round(3).tolist())
    profiles = {gs: [g.sort_values("hour")["r"].values for _, g in d.groupby("window_id")]
                for gs, d in st.groupby("grid_station")}
    pool = pool_v5()
    old = build()[1]                                     # Submission #4: its own errors against its own truth
    f_old = pd.read_parquet(FEAT / "train_b_oof.parquet")[key + ["pred_oof"]].rename(columns=dict(pred_oof="old"))
    v = pool.merge(f_old, on=key).assign(truth=lambda x: x["pred"].astype(float) + x["resid"])
    v = v.merge(feeders[["feeder_id", "grid_station", "priority_weight", "critical"]], on="feeder_id")
    in_fold = np.zeros(len(v), bool)
    for _, ((a, b), _) in FOLDS.items():
        in_fold |= v["date"].between(a, b).values
    v = v[in_fold]
    rng, cases = np.random.default_rng(42), []
    for (d, gs), g in v.groupby(["date", "grid_station"]):
        g = g.sort_values(["feeder_id", "hour"])
        fl = g["feeder_id"].unique()
        assert len(g) == len(fl) * 24
        P, P_old, T = (g[c].values.astype(float).reshape(len(fl), 24) for c in ("pred", "old", "truth"))
        fw = g.groupby("feeder_id")[["priority_weight", "critical"]].first().loc[fl]
        prof = profiles[gs][rng.integers(len(profiles[gs]))]
        cases.append(dict(date=d, gs=gs, fl=list(fl), fold="A" if d < pd.Timestamp("2026-01-01") else "B",
                          P=P, P_old=P_old, T=T, A=T.sum(0) * prof,
                          w=fw["priority_weight"].values.astype(float), c=fw["critical"].values.astype(int)))
    return cases, pool, old


def load(basis="old", forecast="new"):
    """basis "old": Submission #4 forecast and truth_table(). basis "v5": the new one; forecast "old" there = Submission #4's."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"cases_{basis}.pkl"
    if not f.exists():
        f.write_bytes(pickle.dumps(build() if basis == "old" else build_v5()))
    r = pickle.loads(f.read_bytes())
    if basis == "old":
        return r
    if forecast == "old":
        return [{**c, "P": c["P_old"]} for c in r[0]], r[2]
    return r[0], r[1]


if __name__ == "__main__":
    for b in sys.argv[1:] or ["old"]:
        c, p = load(b)
        P, T = np.concatenate([x["P"].sum(0) for x in c]), np.concatenate([x["T"].sum(0) for x in c])
        print(b, len(c), "cases,", len(p), "pool rows, station-hour RMSE", round(float(np.sqrt(((P - T) ** 2).mean())), 3))
