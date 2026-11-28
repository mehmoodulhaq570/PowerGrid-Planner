"""Task C replay simulator: scores a shedding plan with the 6 rules from the problem PDF.

Inputs (one station, one day):
  demand  (F,24) real demand in MW
  shed    (F,24) plan, 1 = switched off
  avail   (24,)  available_mw
  weight  (F,)   priority_weight
  critical(F,)   1 = may not be shed

Rules:
 1. Off hour costs demand x weight.
 2. Feeders left on draw more than available -> every feeder on the station loses the hour, all charged as rule 1.
 3. First hour back after k shed hours in a row draws demand x (1 + 0.12 k), k capped at 3.
    Only planned shed hours count towards k. Counts in the overload check.
 4. Shedding a critical feeder is ignored and charged 30 per hour.
 5. More than 6 shed hours in the day: 15 per extra hour.
 6. More than 2 shed hours in a row: 15 per extra hour.
"""
from __future__ import annotations

import numpy as np

PICKUP, K_CAP = 0.12, 3
CRIT_PEN, DAILY_MAX, DAILY_PEN, RUN_MAX, RUN_PEN = 30.0, 6, 15.0, 2, 15.0


def replay_station(demand, shed, avail, weight, critical, detail=False):
    demand = np.asarray(demand, float)
    shed = np.asarray(shed, int).copy()
    weight = np.asarray(weight, float)
    critical = np.asarray(critical, int)
    F, H = demand.shape

    crit_pen = CRIT_PEN * (shed * critical[:, None]).sum()
    shed[critical == 1] = 0                                  # rule 4: instruction ignored

    cost_shed = cost_over = 0.0
    k = np.zeros(F, int)                                     # planned shed hours in a row so far
    overload_hours = []
    for h in range(H):
        on = shed[:, h] == 0
        draw = demand[:, h] * (1 + PICKUP * np.minimum(k, K_CAP) * (k > 0))
        load = draw[on].sum()
        if load > avail[h] + 1e-9:                           # rule 2
            cost_over += (demand[:, h] * weight).sum()
            overload_hours.append(h)
        else:                                                # rule 1
            cost_shed += (demand[~on, h] * weight[~on]).sum()
        k = np.where(shed[:, h] == 1, k + 1, 0)

    daily = shed.sum(1)
    pen_daily = DAILY_PEN * np.clip(daily - DAILY_MAX, 0, None).sum()
    pen_run = 0.0
    for f in range(F):
        run = 0
        for h in range(H):
            run = run + 1 if shed[f, h] else 0
            if run > RUN_MAX:
                pen_run += RUN_PEN
    total = cost_shed + cost_over + crit_pen + pen_daily + pen_run
    if detail:
        return dict(total=total, shed=cost_shed, overload=cost_over, critical=crit_pen,
                    daily=pen_daily, run=pen_run, overload_hours=overload_hours)
    return total


def replay_all(df, plan_col="shed", demand_col="demand_true"):
    """df: one row per window x feeder x hour with grid_station, priority_weight, critical,
    available_mw, demand and plan columns. Returns total cost and a per station-day table."""
    import pandas as pd
    rows = []
    for (w, gs), g in df.groupby(["window_id", "grid_station"]):
        g = g.sort_values(["feeder_id", "hour"])
        fl = g["feeder_id"].unique()
        D = g[demand_col].values.reshape(len(fl), 24)
        S = g[plan_col].values.reshape(len(fl), 24)
        A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values
        fw = g.groupby("feeder_id", sort=True)[["priority_weight", "critical"]].first().loc[fl]
        r = replay_station(D, S, A, fw["priority_weight"].values, fw["critical"].values, detail=True)
        r.update(window_id=w, grid_station=gs, n_overload=len(r.pop("overload_hours")))
        rows.append(r)
    t = pd.DataFrame(rows)
    return float(t["total"].sum()), t
