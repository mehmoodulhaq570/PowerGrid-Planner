"""Two checks on validation station-days (every 6th of the 920, so all 5 stations, errors only from days more than 7 days away):
  1. Search effort against cost and time.
  2. The app's overload chance: at which error size does the expected number of overload hours match the real one?
Run: C_NEXT_CACHE=<scratch folder> python experiments/v5/check_planner.py
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "c_next")]
import cases  # noqa: E402
from planner_next import ErrorPool, Station, plan_station_next  # noqa: E402
from replay import replay_station  # noqa: E402

EFFORT = {"starts 2, shakes 5 (chosen)": dict(starts=2, shakes=5), "starts 2, shakes 2": dict(starts=2, shakes=2),
          "starts 1, shakes 0": dict(starts=1, shakes=0)}
SCALES = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]


def init():
    global C, P
    c, p = cases.load("v5")
    C, P = c[::6], ErrorPool(p)


def one(i):
    c, out = C[i], {}
    E, q = P.scenarios(c["P"], c["fl"], c["date"], exclude_days=7, rel="feeder", scale=1.0)
    for name, kw in EFFORT.items():
        t = time.time()
        s, _ = plan_station_next(c["P"], c["A"], c["w"], c["c"], E * 1.1, q, **kw)
        r = replay_station(c["T"], s, c["A"], c["w"], c["c"], detail=True)
        out[name + "|cost"], out[name + "|sec"] = r["total"], time.time() - t
        if "chosen" in name:
            out["real"], out["fold"] = len(r["overload_hours"]), c["fold"]
            for x in SCALES:
                st = Station(np.clip(c["P"][None] + E * x, 0, None), q, c["A"], c["w"], c["c"])
                out[f"x{x}"] = float((st.over(st.draw(s).sum(0)) * st.q).sum())
    return out


if __name__ == "__main__":
    init()
    n = len(C)
    with Pool(4, init) as pool:
        t = pd.DataFrame(pool.map(one, range(n), chunksize=4))
    print(n, "station-days")
    for k in EFFORT:
        print(f"{k:28s} cost {t[k + '|cost'].sum():8.0f}   {t[k + '|sec'].mean() * 75:4.0f} s per 75 station-days")
    print("\noverload hours, real and expected by error size")
    print(t.groupby("fold")[["real"] + [f"x{x}" for x in SCALES]].sum().round(0).to_string())
