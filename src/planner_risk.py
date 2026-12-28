"""Task C: risk-aware planner.

The greedy planner (src/planner.py) uses one flat safety margin. Here, for each station-day:
  1. Make candidate plans with the greedy planner at several margins and spreads.
  2. Make S demand scenarios: forecast + a past forecast error of the same feeders and hours
     (one whole past day per scenario, so errors keep their real links across feeders and hours).
     Errors come from Task B out-of-fold predictions (models/task_c_resid.parquet).
  3. Score every candidate with the replay rules on every scenario; keep the lowest mean cost.
  4. Local search: flip single feeder-hours of the kept plan while the mean cost drops.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from planner import plan_station

PICKUP, K_CAP = 0.12, 3
CRIT_PEN, DAILY_MAX, DAILY_PEN, RUN_MAX, RUN_PEN = 30.0, 6, 15.0, 2, 15.0
MARGINS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
SPREADS = [0.0, 2.0]


def fixed_penalties(shed, critical):
    crit = CRIT_PEN * (shed * critical[:, None]).sum()
    s = shed * (critical[:, None] == 0)
    daily = DAILY_PEN * np.clip(s.sum(1) - DAILY_MAX, 0, None).sum()
    run = np.zeros(s.shape[0], int)
    n = 0
    for h in range(s.shape[1]):
        run = np.where(s[:, h] == 1, run + 1, 0)
        n += int((run > RUN_MAX).sum())
    return crit + daily + RUN_PEN * n


def replay_batch(D, shed, avail, weight, critical):
    """Replay one plan on S demand scenarios. D: (S, F, H). Returns (S,) costs (same rules as replay.py)."""
    shed = np.asarray(shed, int).copy()
    pen = fixed_penalties(shed, critical)
    shed[critical == 1] = 0
    S, F, H = D.shape
    k = np.zeros(F)
    cost = np.zeros(S)
    Dw = D * weight[None, :, None]
    for h in range(H):
        off = shed[:, h] == 1
        fac = 1 + PICKUP * np.minimum(k, K_CAP) * (k > 0)
        load = D[:, ~off, h] @ fac[~off]
        over = load > avail[h] + 1e-9
        cost += np.where(over, Dw[:, :, h].sum(1), Dw[:, off, h].sum(1))
        k = np.where(off, k + 1, 0)
    return cost + pen


def plan_station_risk(P, A, w, c, R, local_search=True, max_passes=2):
    """P (F,24) forecast, R (S,F,24) error scenarios. Returns the plan with the lowest mean scenario cost."""
    D = np.clip(P[None] + R, 0, None)
    best, best_cost, seen = None, np.inf, set()
    for mg in MARGINS:
        for sp in SPREADS:
            s = plan_station(P, A, w, c, mg, sp)
            key = s.tobytes()
            if key in seen:
                continue
            seen.add(key)
            v = replay_batch(D, s, A, w, c).mean()
            if v < best_cost:
                best, best_cost = s, v
    if local_search:
        elig = np.where(np.asarray(c) == 0)[0]
        for _ in range(max_passes):
            improved = False
            for h in range(P.shape[1]):
                for f in elig:
                    t = best.copy()
                    t[f, h] ^= 1
                    v = replay_batch(D, t, A, w, c).mean()
                    if v < best_cost - 1e-6:
                        best, best_cost, improved = t, v, True
            if not improved:
                break
    return best, best_cost


class ResidPool:
    """Past forecast errors (truth - forecast) per date x feeder x hour."""

    def __init__(self, resid: pd.DataFrame):
        r = resid.dropna(subset=["resid"])
        self.piv = r.pivot_table(index="date", columns=["feeder_id", "hour"], values="resid")
        self.dates = self.piv.index.values

    def sample(self, feeders, S, rng, exclude=None, gap_days=7):
        """S whole past days for these feeders -> (S, F, 24). Missing values = 0 error."""
        cols = [(f, h) for f in feeders for h in range(24)]
        sub = self.piv.reindex(columns=cols)
        ok = sub.notna().mean(1).values > 0.8                 # days where most feeders have an error value
        if exclude is not None:
            ok &= np.abs((self.dates - np.datetime64(exclude)) / np.timedelta64(1, "D")) > gap_days
        idx = np.where(ok)[0]
        pick = rng.choice(idx, size=S, replace=len(idx) < S)
        return np.nan_to_num(sub.values[pick]).reshape(S, len(feeders), 24)


def _seed(x) -> int:
    """Window ids are usually 0, 1, 2, ...; any other label gets a fixed number of its own."""
    try:
        return int(x)
    except (TypeError, ValueError):
        return zlib.crc32(str(x).encode())


def plan_all_risk(df, pool: ResidPool, pred_col="demand_mw", S=40, seed=0, local_search=True, scale=1.0):
    """Same input/output as planner.plan_all, risk-aware."""
    df = df.sort_values(["window_id", "grid_station", "feeder_id", "hour"]).copy()
    out = np.zeros(len(df), int)
    pos = 0
    for (wid, gs), g in df.groupby(["window_id", "grid_station"], sort=False):
        fl = list(g["feeder_id"].unique())
        P = g[pred_col].values.reshape(len(fl), 24)
        A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values
        fw = g.groupby("feeder_id", sort=False)[["priority_weight", "critical"]].first().loc[fl]
        rng = np.random.default_rng([seed, _seed(wid), _seed(str(gs).strip("GS") or 0)])
        R = pool.sample(fl, S, rng) * scale
        s, _ = plan_station_risk(P, A, fw["priority_weight"].values.astype(float),
                                 fw["critical"].values.astype(int), R, local_search)
        out[pos:pos + len(g)] = s.ravel()
        pos += len(g)
    df["shed"] = out
    return df


def plan_outlook(df, pool: ResidPool, pred_col="demand_mw", S=200, seed=1, scale=1.0):
    """What the finished plan may meet on the real day. It never changes the plan.

    Replays each station-day on S past error days (real size, not scaled). The seed differs from the
    planner's, so the plan is not judged on the same scenarios that picked it.
    Returns (hours, days):
      hours: window x station x hour with p_overload and the 10-90% range of station demand
      days:  window x station with the mean plan cost and mean number of overload hours
    """
    hours, days = [], []
    df = df.sort_values(["window_id", "grid_station", "feeder_id", "hour"])
    for (wid, gs), g in df.groupby(["window_id", "grid_station"], sort=False):
        fl = list(g["feeder_id"].unique())
        P = g[pred_col].values.reshape(len(fl), 24)
        shed = g["shed"].values.reshape(len(fl), 24)
        A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values
        fw = g.groupby("feeder_id", sort=False)[["priority_weight", "critical"]].first().loc[fl]
        w, c = fw["priority_weight"].values.astype(float), fw["critical"].values.astype(int)
        if hasattr(pool, "scenarios"):                       # planner_next.ErrorPool: errors scaled with the load
            R = pool.scenarios(P, fl, g["date"].iloc[0], rel="feeder", scale=scale)[0]
        else:
            R = pool.sample(fl, S, np.random.default_rng([seed, _seed(wid), _seed(str(gs).strip("GS") or 0)]))
        D = np.clip(P[None] + R, 0, None)
        off = (shed == 1) & (c[:, None] == 0)
        over = np.zeros((len(D), 24), bool)
        k = np.zeros(len(fl))
        for h in range(24):
            fac = 1 + PICKUP * np.minimum(k, K_CAP)
            over[:, h] = (D[:, ~off[:, h], h] @ fac[~off[:, h]]) > A[h] + 1e-9
            k = np.where(off[:, h], k + 1, 0)
        lo, hi = np.percentile(D.sum(1), [10, 90], axis=0)
        hours.append(pd.DataFrame(dict(window_id=wid, grid_station=gs, hour=range(24),
                                       p_overload=over.mean(0), demand_lo=lo, demand_hi=hi)))
        days.append(dict(window_id=wid, grid_station=gs, cost_mean=float(replay_batch(D, shed, A, w, c).mean()),
                         overload_hours=float(over.sum(1).mean())))
    return pd.concat(hours, ignore_index=True), pd.DataFrame(days)
