"""Score submissions on the 4 backtest cases against corrected demand.

The stored answers have two faults: hours after half-hour outages still hold 12-36% pick-up surges, and hours without a
reading (mostly peak shedding hours) are filled with a nearby-day median that is wrong by about 0.8 MW. truth.py makes a
better estimate. Supply is rebuilt from it with each case's own supply/demand ratio, then both versions plan again.

Run: python experiments/v5/score_true.py            Submission #4 against version 5
"""
import shutil
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402
from replay import replay_all  # noqa: E402

CASES = {"case1_JulOct25": "JulOct2025", "case2_JulOct25": "JulOct2025",
         "case3_MayJun26": "MayJun2026", "case4_MayJun26": "MayJun2026"}
TRUTH = ROOT / "experiments" / "v5" / "truth.parquet"          # made by truth.py


def make_case(case, truth, out: Path) -> pd.DataFrame:
    """Copy of the case with supply = corrected station demand x the case's own supply/demand ratio.
    Returns the answers: one row per feeder-hour with demand_true and read."""
    c = ROOT / "backtest" / case
    shutil.copytree(c / "test", out / "test", dirs_exist_ok=True)
    fe = pd.read_csv(c / "feeders.csv")[["feeder_id", "grid_station", "priority_weight", "critical"]]
    d = pd.read_csv(c / "test" / "task_b_rows.csv", parse_dates=["date"]).merge(truth, on=["feeder_id", "date", "hour"], how="left")
    d = d.merge(pd.read_csv(c / "answers" / "answer_b.csv")[["row_id", "demand"]], on="row_id").merge(fe, on="feeder_id")
    d["old"] = d["demand"].fillna(0)
    d["demand_true"] = d["true"].fillna(d["old"])
    d["read"] = d["read"].eq(True)
    key = ["window_id", "grid_station", "date", "hour"]
    s = pd.read_csv(c / "test" / "station_supply.csv", parse_dates=["date"]).merge(d.groupby(key)[["old", "demand_true"]].sum().reset_index(), on=key)
    s["available_mw"] = (s["available_mw"] / s["old"] * s["demand_true"]).round(2)
    s = s[key + ["available_mw"]]
    s.to_csv(out / "test" / "station_supply.csv", index=False)
    return d.drop(columns="demand").merge(s, on=key)


def score(d, r) -> dict:
    d = d.merge(r["sub_b"], on="row_id").merge(r["sub_c"], on="row_id")
    k = d["read"]
    e, y = (d["demand_mw"] - d["demand_true"])[k], d["demand_true"][k]
    cost, t = replay_all(d)
    none, _ = replay_all(d.assign(none=0), "none")
    return dict(B_rmse=float(np.sqrt((e ** 2).mean())), B_r2=float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                C_cost=cost, C_saving=1 - cost / none, overload_cost=t["overload"].sum(), shed_cost=t["shed"].sum(),
                penalties=t["daily"].sum() + t["run"].sum(), overload_hours=t["n_overload"].sum())


def one(job):
    case, version, md = job
    with tempfile.TemporaryDirectory() as tmp:
        d = make_case(case, pd.read_parquet(TRUTH), Path(tmp))
        shutil.copy(ROOT / "backtest" / case / "feeders.csv", tmp), shutil.copy(ROOT / "backtest" / case / "calendar.csv", tmp)
        r = predict.run(Path(tmp) / "test", None, log=lambda *a: None, models_dir=md)
    o = r["outlook_days"]
    return dict(version=version, case=case, **score(d, r), expected_cost=o["cost_mean"].sum(), expected_overload_hours=o["overload_hours"].sum())


def main(versions=None):
    versions = versions or {"Submission #4": ROOT / "backtest" / "models_{}", "Version 5": ROOT / "experiments" / "v5" / "heldout" / "{}"}
    jobs = [(c, v, str(md).format(per)) for v, md in versions.items() for c, per in CASES.items()]
    with Pool(4) as pool:
        t = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    for v, g in t.groupby("version", sort=False):
        g = g.drop(columns="version").set_index("case")
        g.loc["mean"] = g.mean()
        print(v + "\n" + g.round(4).to_string() + "\n")
    t.to_csv(ROOT / "experiments" / "v5" / "backtest_corrected.csv", index=False)


if __name__ == "__main__":
    main()
