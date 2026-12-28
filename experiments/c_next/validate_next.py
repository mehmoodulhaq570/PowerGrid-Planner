"""Validation of planner_next.py on the 920 station-days of src/tune_c_risk.py.

Three worlds (all replay the plan on the true demand):
  main    supply = forecast x test ratio, errors only from days more than 7 days away (the official check)
  strict  same, but the whole fold period (June 23 - Nov 8, 2025 / from Apr 23, 2026) is left out of the pool
  true    supply = TRUE demand x test ratio, as in src/make_backtest.py, with the strict pool

Run: python validate_next.py <name> [key=value ...] [--set=tune|check|all] [--world=main] [--basis=old|v5] [--forecast=new|old]
     python validate_next.py baseline ...      the submitted planner (planner_risk, 40 scenarios x 1.3)
--basis=v5: new forecast, corrected truth, supply = true demand x test ratio (cases.build_v5); only world "main"
or "strict" there.
"tune" = every other day of the 184, used for choices; "check" = the other days.
Per station-day costs go to the cache folder as <world>_<name>_<set>.csv; compare with compare.py.
"""
from __future__ import annotations

import ast
import sys
import time

import numpy as np
import pandas as pd

import cases as C
from planner_next import DEFAULT, ErrorPool, plan_station_next
from planner_risk import ResidPool, plan_station_risk
from replay import replay_station

DROP = {"A": ("2025-06-23", "2025-11-08"), "B": ("2026-04-23", "2026-12-31")}


def flag(k, d):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def run(name, opts, which="tune", world="main", basis="old", forecast="new"):
    cs, pdf = C.load(basis, forecast)
    pdf = pdf.assign(date=pd.to_datetime(pdf["date"]))
    if which != "all":
        days = sorted({c["date"] for c in cs})
        keep = set(days[::2] if which == "tune" else days[1::2])
    base = name.startswith("baseline")
    if base:
        pools = {f: ResidPool(pdf if world == "main" else pdf[~pdf["date"].between(*DROP[f])]) for f in "AB"}
    else:
        pool = ErrorPool(pdf)
    o = {**DEFAULT, **opts}
    srng = np.random.default_rng(7)
    t0, rows = time.time(), []
    for c in cs:
        A = c["A_true"] if world == "true" else c["A"]
        if base:                                       # drawn for every case, so the draws match src/tune_c_risk.py
            R = pools[c["fold"]].sample(c["fl"], 40, srng, exclude=c["date"]) * opts.get("scale", 1.3)
        if which != "all" and c["date"] not in keep:
            continue
        if base:
            s, est = plan_station_risk(c["P"], A, c["w"], c["c"], R, local_search=bool(opts.get("local")))
        else:
            E, q = pool.scenarios(c["P"], c["fl"], c["date"], 7, drop=None if world == "main" else DROP[c["fold"]], **o)
            s, est = plan_station_next(c["P"], A, c["w"], c["c"], E, q, **o)
        r = replay_station(c["T"], s, A, c["w"], c["c"], detail=True)
        rows.append(dict(fold=c["fold"], date=c["date"], gs=c["gs"], cost=r["total"], shed=r["shed"], over=r["overload"],
                         pen=r["daily"] + r["run"], n_over=len(r["overload_hours"]), est=est))
    t = pd.DataFrame(rows)
    world = ("v5_" if basis == "v5" else "") + world
    t.to_csv(C.CACHE / f"{world}_{name}_{which}.csv", index=False)
    f = t.groupby("fold")["cost"].sum()
    print(f"{world:9s} {which:5s} {name:24s} A {f['A']:8.0f}  B {f['B']:8.0f}  total {f.sum():8.0f} | est {t.est.sum():8.0f} "
          f"shed {t.shed.sum():7.0f} over {t.over.sum():6.0f} pen {t.pen.sum():6.0f} n_over {t.n_over.sum():4d}  "
          f"({time.time() - t0:.0f}s)", flush=True)
    return t


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    run(a[0], {k: ast.literal_eval(v) for k, v in (x.split("=") for x in a[1:])},
        flag("set", "tune"), flag("world", "main"), flag("basis", "old"), flag("forecast", "new"))
