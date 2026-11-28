"""Task C: shedding planner.

For each station and day, hour by hour:
  1. Draw of every feeder if it stays on = forecast x pick-up factor (if it was shed just before).
  2. Allowed load = available_mw / (1 + margin). The margin covers forecast error.
  3. If the station fits, shed nothing. Otherwise try every on/off combination of the feeders that
     may be shed (at most 2^8 = 256) and keep the cheapest one that fits.
     Cost of a combination = forecast demand x priority_weight
                             + 15 if it makes a 3rd hour in a row (rule 6)
                             + 15 if it goes past 6 hours in the day (rule 5).
  4. If no combination fits even with every non-critical feeder off, an overload is expected
     whatever we do, so we shed nothing that hour (shedding would only add cost).
Critical feeders are never shed.
"""
from __future__ import annotations

import itertools

import numpy as np

PICKUP, K_CAP = 0.12, 3
RUN_MAX, DAILY_MAX, PEN = 2, 6, 15.0


def plan_station(pred, avail, weight, critical, margin=0.05, spread=0.0):
    """spread: extra cost per hour a feeder has already been shed today. Spreads cuts across
    feeders so cheap feeders do not use up their 6-hour budget early (tuned on validation)."""
    pred = np.asarray(pred, float)
    F, H = pred.shape
    weight = np.asarray(weight, float)
    elig = np.where(np.asarray(critical) == 0)[0]
    combos = np.array(list(itertools.product([0, 1], repeat=len(elig))), dtype=bool)   # (C, E)
    shed = np.zeros((F, H), int)
    k = np.zeros(F, int)          # shed hours in a row so far
    daily = np.zeros(F, int)
    for h in range(H):
        draw = pred[:, h] * (1 + PICKUP * np.minimum(k, K_CAP) * (k > 0))
        allowed = avail[h] / (1 + margin)
        total = draw.sum()
        if total > allowed:
            d_e = draw[elig]
            freed = combos @ d_e                                  # MW freed by each combination
            cost = combos @ (pred[elig, h] * weight[elig])
            pen = (k[elig] >= RUN_MAX) * PEN + (daily[elig] >= DAILY_MAX) * PEN + spread * daily[elig]
            cost = cost + combos @ pen
            fits = total - freed <= allowed
            if fits.any():
                c = np.where(fits)[0][np.argmin(cost[fits])]
                shed[elig[combos[c]], h] = 1
        k = np.where(shed[:, h] == 1, k + 1, 0)
        daily += shed[:, h]
    return shed


def plan_all(df, margin=0.05, pred_col="demand_mw", spread=0.0):
    """df: one row per window x feeder x hour with grid_station, priority_weight, critical,
    available_mw and the forecast. Returns df with a 'shed' column."""
    df = df.sort_values(["window_id", "grid_station", "feeder_id", "hour"]).copy()
    out = np.zeros(len(df), int)
    pos = 0
    for (_, _), g in df.groupby(["window_id", "grid_station"], sort=False):
        fl = g["feeder_id"].unique()
        P = g[pred_col].values.reshape(len(fl), 24)
        A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values
        fw = g.groupby("feeder_id", sort=False)[["priority_weight", "critical"]].first().loc[fl]
        S = plan_station(P, A, fw["priority_weight"].values, fw["critical"].values, margin, spread)
        out[pos:pos + len(g)] = S.ravel()
        pos += len(g)
    df["shed"] = out
    return df
