"""The 4 backtest cases with corrected truth and supply (experiments/v5/score_true.py) and the held-out version 5 models.
Compares the current planner (planner_risk, as stored in the models folder) with planner_next on the same forecast.
The error pool leaves out the whole case period. Run: python backtest_v5.py [name:key=value,key=value ...]"""
from __future__ import annotations

import ast
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

import cases as C

sys.path.insert(0, str(C.ROOT / "experiments" / "v5"))
import predict  # noqa: E402
import score_true as ST  # noqa: E402
from planner_next import ErrorPool, plan_all_risk  # noqa: E402

PERIODS = {"JulOct2025": ("2025-06-23", "2025-11-08"), "MayJun2026": ("2026-04-23", "2026-12-31")}


def one(job):
    case, setups = job
    per, rows = ST.CASES[case], []
    with tempfile.TemporaryDirectory(dir=C.CACHE) as tmp:
        d = ST.make_case(case, pd.read_parquet(ST.TRUTH), Path(tmp))
        for f in ("feeders.csv", "calendar.csv"):
            (Path(tmp) / f).write_bytes((C.ROOT / "backtest" / case / f).read_bytes())
        r = predict.run(Path(tmp) / "test", None, log=lambda *a: None, models_dir=C.ROOT / "experiments" / "v5" / "heldout" / per)
    rows.append(dict(planner="current", case=case, seconds=0, **ST.score(d, r)))
    pool = ErrorPool(C.pool_v5(PERIODS[per]))
    for name, opts in setups:
        t0 = time.time()
        det = plan_all_risk(r["detail"].drop(columns="shed"), pool, **opts)
        rows.append(dict(planner=name, case=case, seconds=round(time.time() - t0, 1),
                         **ST.score(d, dict(sub_b=r["sub_b"], sub_c=det[["row_id", "shed"]]))))
    return rows


if __name__ == "__main__":
    setups = []
    for a in sys.argv[1:] or ["next:"]:
        n, o = a.split(":")
        setups.append((n, {k: ast.literal_eval(v) for k, v in (x.split("=") for x in o.split(",") if x)}))
    with Pool(2) as p:
        t = pd.DataFrame(sum(p.map(one, [(c, setups) for c in ST.CASES], chunksize=1), []))
    for n, g in t.groupby("planner", sort=False):
        g = g.drop(columns="planner").set_index("case")
        g.loc["mean"] = g.mean()
        print(n + "\n" + g[["C_cost", "C_saving", "overload_cost", "shed_cost", "penalties", "overload_hours", "seconds"]].round(3).to_string() + "\n")
    t.to_csv(Path(__file__).resolve().parent / "results" / "backtest_v5.csv", index=False)
