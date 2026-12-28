"""Task C: next planner. Drop-in for planner_risk.plan_all_risk(df, pool, ...).

What changes against src/planner_risk.py:
  1. Scenarios. Forecast errors grow with the load (their size is about 6% of station load all year), so a
     past error is scaled by today's forecast / that day's forecast. Every usable past day is a scenario
     (about 480), with a weight that can prefer the same season. Nothing is drawn at random.
  2. Search. The plan cost is a sum over hours, so the best 24-hour schedule of one feeder, or of two
     feeders together, with all others fixed can be found exactly by dynamic programming over
     (shed hours in a row, shed hours today). We repeat that over all feeders and pairs until the mean
     cost stops falling. It covers add, remove, shift and swap moves, also over several hours at once.
  3. No safety margin: the reserve follows from the scenarios, hour by hour.
Tried and off (experiments/c_next/RESULT.md): `soft` (soft count of near-overloads), `tau` (same season first).
The 6 rules are those of src/replay.py. The only random part (shakes in the search) has a fixed seed:
same input, same plan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import plan_station  # noqa: E402
from planner_risk import ResidPool  # noqa: E402

PICKUP, K_CAP = 0.12, 3
DAILY_MAX, DAILY_PEN, RUN_MAX, RUN_PEN = 6, 15.0, 2, 15.0
STARTS = [(m, s) for s in (0.0, 4.0) for m in (0.0, 0.04, 0.08, 0.12, 0.16)]     # greedy plans (margin, spread)
DEFAULT = dict(rel="feeder", scale=1.1, tau=0.0, soft=0.0, hours=0, bias=1.0, starts=2, pairs=True, shakes=5, search=True)

# ---- one feeder: 22 states (k = shed hours in a row, capped at 3; n = shed hours today, capped at 6; k <= n)
_ST = [(k, n) for n in range(7) for k in range(min(n, 3) + 1)]
_M = len(_ST)
_K, _N = np.array(_ST).T
_NEXT = np.array([[_ST.index((0, n)) for k, n in _ST],                          # [stay on, shed] -> next state
                  [_ST.index((min(k + 1, 3), min(n + 1, 6))) for k, n in _ST]])
_PEN = np.stack([np.zeros(_M), RUN_PEN * (_K >= RUN_MAX) + DAILY_PEN * (_N >= DAILY_MAX)])
_ACT = np.stack([_K, np.full(_M, 4)])                      # column of the hour-cost table: on with k = 0..3, or off
# ---- two feeders: 22 x 22 states, 4 actions
_NEXT2 = np.stack([(_NEXT[a][:, None] * _M + _NEXT[b][None]).ravel() for a in (0, 1) for b in (0, 1)])
_PEN2 = np.stack([(_PEN[a][:, None] + _PEN[b][None]).ravel() for a in (0, 1) for b in (0, 1)])
_ACT2 = np.stack([(_ACT[a][:, None] * 5 + _ACT[b][None]).ravel() for a in (0, 1) for b in (0, 1)])


def _dp(cost, nxt, pen, act):
    """cost (hours, n columns). Returns the best action per hour, from the start of the day."""
    H = cost.shape[0]
    V = np.zeros(nxt.shape[1])
    choice = np.empty((H, nxt.shape[1]), np.int8)
    cols = np.arange(nxt.shape[1])
    for h in range(H - 1, -1, -1):
        Q = cost[h].take(act)
        Q += pen
        Q += V.take(nxt)
        choice[h] = i = Q.argmin(0)
        V = Q[i, cols]
    s, out = 0, np.empty(H, int)
    for h in range(H):
        out[h] = choice[h, s]
        s = nxt[out[h], s]
    return out


def _run_before(x):
    """Shed hours in a row just before each hour, capped at 3."""
    k = np.zeros(x.shape, int)
    for h in range(1, x.shape[-1]):
        k[..., h] = np.where(x[..., h - 1] == 1, np.minimum(k[..., h - 1] + 1, K_CAP), 0)
    return k


def _penalty(shed):
    x = np.zeros(len(shed), int)
    n = 0
    for h in range(shed.shape[1]):
        x = np.where(shed[:, h] == 1, x + 1, 0)
        n += int((x > RUN_MAX).sum())
    return RUN_PEN * n + DAILY_PEN * np.clip(shed.sum(1) - DAILY_MAX, 0, None).sum()


class Station:
    """Mean plan cost of one station-day on weighted scenarios D (S, F, 24); q (S,) or (S, 24) sums to 1."""

    def __init__(self, D, q, avail, weight, critical, soft=0.0):
        self.S, self.F, self.H = D.shape
        self.D = D.transpose(1, 0, 2).astype(np.float32)               # (F, S, 24)
        self.q = np.broadcast_to(q[:, None] if q.ndim == 1 else q, (self.S, self.H)).astype(np.float32)
        self.avail = np.where(np.isfinite(avail), avail, np.inf).astype(np.float32)
        self.w, self.soft = np.asarray(weight, np.float32), np.broadcast_to(np.float32(soft), (self.H,))
        self.elig = np.where(np.asarray(critical) == 0)[0]
        self.Dw = self.D * self.w[:, None, None]
        self.all = self.Dw.sum(0)                                      # overload cost (S, 24)
        self.mean_dw = np.einsum("fsh,sh->fh", self.Dw, self.q)
        fac = np.array([1.0, 1.12, 1.24, 1.36, 0.0], np.float32)
        self.X = self.D[:, None] * fac[None, :, None, None]            # draw (F, 5 states, S, 24)

    def over(self, load, hs=slice(None)):
        gap = load - self.avail[hs]
        if not self.soft.any():
            return (gap > 1e-6).astype(np.float32)
        return np.clip(gap / (2 * self.soft[hs]) + 0.5, 0, 1)

    def draw(self, shed, g=None):
        """(feeders, S, 24) load of every feeder (or of the feeders g) under the plan."""
        g = np.arange(self.F) if g is None else np.asarray(g)
        a = np.where(shed[g] == 1, 4, _run_before(shed[g]))
        return self.X[g[:, None], a, :, np.arange(self.H)[None]].transpose(0, 2, 1)

    def cost(self, shed, tot=None, off=None):
        if tot is None:
            tot, off = self.draw(shed).sum(0), np.einsum("fsh,fh->sh", self.Dw, shed.astype(np.float32))
        ov = self.over(tot)
        return float(((ov * (self.all - off) + off) * self.q).sum()) + _penalty(shed)

    def improve(self, shed, pairs=True, max_passes=12, eps=1e-3):
        shed = np.where(np.isin(np.arange(self.F), self.elig)[:, None], shed, 0).astype(int)
        cur = self.cost(shed)
        dr = self.draw(shed)
        tot = dr.sum(0)
        off = np.einsum("fsh,fh->sh", self.Dw, shed.astype(np.float32))
        singles = [(f,) for f in self.elig]
        doubles = [(a, b) for i, a in enumerate(self.elig) for b in self.elig[i + 1:]]
        idle, n_groups = 0, len(singles) + (len(doubles) if pairs else 0)
        for _ in range(max_passes):
            for grp in singles + (doubles if pairs else []):
                if idle >= n_groups:
                    return shed, cur
                idle += 1
                g = list(grp)
                L = tot - dr[g].sum(0)
                so = off - np.einsum("fsh,fh->sh", self.Dw[g], shed[g].astype(np.float32))
                hs = np.where((L + self.X[g, 3].sum(0)).max(0) > self.avail - self.soft)[0]   # other hours cannot overload
                day = slice(hs[0], hs[-1] + 1) if len(hs) else slice(0, 0)       # nothing to decide outside these hours
                hs = day                                                         # one range of hours: views, no copies
                new = np.zeros((len(g), self.H), int)
                loss = ((self.all - so) * self.q)[:, hs]
                if len(g) == 1:
                    f = g[0]
                    c = np.zeros((self.H, 5))
                    ov = self.over(L[:, hs] + self.X[f][:, :, hs], hs)                   # (5, S, hs)
                    c[hs] = np.einsum("ash,sh->ha", ov, loss)
                    c[:, 4] += self.mean_dw[f]                                           # its own shed cost ...
                    c[hs, 4] -= np.einsum("sh,sh->h", ov[4], self.Dw[f][:, hs] * self.q[:, hs])   # ... if no overload
                    new[0, day] = _dp(c[day], _NEXT, _PEN, _ACT)
                else:
                    f, e = g
                    c = np.zeros((self.H, 5, 5))
                    left = L[:, hs] + self.X[f][:, :, hs]                                  # (5, S, hs)
                    if self.soft.any():
                        ov = self.over(left[:, None] + self.X[e][None][..., hs], hs)       # (5, 5, S, hs)
                    else:                                                                  # same thing, much faster
                        ov = (left[:, None] > (self.avail[hs] + 1e-6 - self.X[e][..., hs])[None]).astype(np.float32)
                    c[hs] = np.einsum("absh,sh->hab", ov, loss)
                    c[:, 4, :] += self.mean_dw[f][:, None]
                    c[:, :, 4] += self.mean_dw[e][:, None]
                    c[hs, 4, :] -= np.einsum("bsh,sh->hb", ov[4], self.Dw[f][:, hs] * self.q[:, hs])
                    c[hs, :, 4] -= np.einsum("ash,sh->ha", ov[:, 4], self.Dw[e][:, hs] * self.q[:, hs])
                    act = _dp(c.reshape(self.H, 25)[day], _NEXT2, _PEN2, _ACT2)
                    new[0, day], new[1, day] = act // 2, act % 2
                if (new == shed[g]).all():
                    continue
                t = shed.copy()
                t[g] = new
                dn = self.draw(t, g)
                tn, fn = L + dn.sum(0), so + np.einsum("fsh,fh->sh", self.Dw[g], new.astype(np.float32))
                v = self.cost(t, tn, fn)
                if v < cur - eps:
                    shed, cur, idle = t, v, 0
                    dr[g], tot, off = dn, tn, fn
        return shed, cur


class ErrorPool(ResidPool):
    """Past forecast errors. resid: date, feeder_id, hour, resid (truth - forecast), and if possible
    `pred` (the forecast of that day), needed to scale errors with the load. Without `pred`, errors are
    used in MW as they are."""

    def __init__(self, resid: pd.DataFrame):
        if hasattr(resid, "piv"):                                  # a planner_risk.ResidPool
            resid = resid.piv.stack([0, 1], future_stack=True).rename("resid").reset_index()
        r = resid.dropna(subset=["resid"]).assign(date=lambda x: pd.to_datetime(x["date"]))
        self.E = r.pivot_table(index="date", columns=["feeder_id", "hour"], values="resid")
        self.P = r.pivot_table(index="date", columns=["feeder_id", "hour"], values="pred").reindex(
            index=self.E.index, columns=self.E.columns) if "pred" in r else None
        self.dates = pd.DatetimeIndex(self.E.index)
        self.piv = self.E                                          # so ResidPool.sample() (used by plan_outlook) works too

    def scenarios(self, P, feeders, date, exclude_days=None, rel="station", scale=1.0, tau=0.0, hours=0,
                  bias=1.0, drop=None, **_):
        """All usable past days as errors (S, F, 24) for forecast P, and their weights (S,).

        rel    "station": error x today's station forecast / that day's (per hour); "feeder": same per feeder; None: MW
        tau    0 = all days equal; else weight exp(-(days apart in the year / tau)^2 / 2) + 0.1
        hours  also use the errors of the hours up to +-hours (more scenarios)
        bias   1 = keep the mean error of the pool, 0 = remove it
        exclude_days  leave out days closer than this to `date` (validation); drop: (from, to) period to leave out
        """
        cols = pd.MultiIndex.from_product([feeders, range(24)])
        E = self.E.reindex(columns=cols).values
        ok = np.isfinite(E).mean(1) > 0.6
        date = pd.Timestamp(date)
        if exclude_days is not None:
            ok &= np.abs((self.dates - date).days) > exclude_days
        if drop is not None:
            ok &= ~((self.dates >= drop[0]) & (self.dates <= drop[1]))
        F = len(feeders)
        E = E[ok].reshape(-1, F, 24)
        if self.P is not None and rel:
            Q = self.P.reindex(columns=cols).values[ok].reshape(-1, F, 24)
            Q = np.where(np.isfinite(Q), Q, P[None])
            if rel == "station":
                r = (P.sum(0)[None] / np.maximum(Q.sum(1), 1e-6))[:, None]
            else:
                r = P[None] / np.maximum(Q, 0.05)
            E = E * np.clip(r, 0.33, 3.0)
        # a missing error takes the same feeder's and hour's error of another day (feeder errors are almost unrelated);
        # counting it as 0 would make the day look safer than it is
        rng = np.random.default_rng(4321)
        for i, h in zip(*np.where(~np.isfinite(E).all(0))):
            have = np.isfinite(E[:, i, h])
            E[~have, i, h] = rng.choice(E[have, i, h], (~have).sum()) if have.any() else 0.0
        q = np.ones(len(E))
        if tau:
            d = np.abs(self.dates[ok].dayofyear.values - date.dayofyear)
            d = np.minimum(d, 365 - d)
            q = np.exp(-0.5 * (d / tau) ** 2) + 0.1
        if bias != 1:
            E = E - (1 - bias) * np.average(E, axis=0, weights=q)[None]
        if hours:
            sh = [np.roll(E, j, axis=2) * (P.sum(0) / np.roll(P.sum(0), j))[None, None] for j in range(-hours, hours + 1)]
            E, q = np.concatenate(sh), np.tile(q, len(sh))
        return E * scale, q / q.sum()


def plan_station_next(P, A, w, c, E, q, soft=0.0, starts=2, pairs=True, shakes=5, search=True, **_):
    """P (F, 24) forecast, E (S, F, 24) error scenarios with weights q. Returns (plan, mean cost)."""
    if not (P.sum(0) * 1.6 > np.nan_to_num(A, nan=np.inf)).any():
        return np.zeros(P.shape, int), 0.0                             # supply far above any demand
    st = Station(np.clip(P[None] + E, 0, None), q, A, w, c, soft=soft * P.sum(0))
    A_ = np.where(np.isfinite(A), A, 1e9)
    if not search:                                                     # greedy candidates only (for the ablation)
        cand = [plan_station(P, A_, w, c, mg, sp) for mg, sp in STARTS]
        v = [st.cost(s) for s in cand]
        return cand[int(np.argmin(v))], min(v)
    # quick search (one feeder at a time) from many greedy plans, full search from the best few
    quick = [st.improve(plan_station(P, A_, w, c, mg, sp), pairs=False) for mg, sp in STARTS]
    quick.append(st.improve(np.zeros(P.shape, int), pairs=False))
    top = []
    for i in np.argsort([v for _, v in quick], kind="stable"):
        if not any((quick[i][0] == s).all() for s in top):
            top.append(quick[i][0])
    best, cost = min((st.improve(s, pairs=pairs) for s in top[:starts]), key=lambda x: x[1])
    # shake: redraw a few hours of 3 feeders, search again, keep only if the mean cost falls
    rng = np.random.default_rng(12345)
    for _ in range(shakes):
        t = best.copy()
        f = rng.choice(st.elig, min(3, len(st.elig)), replace=False)
        h = int(rng.integers(8, 20))
        t[f, h:h + 5] = rng.random((len(f), 5)) < 0.3
        t, v = st.improve(t, pairs=pairs)
        if v < cost - 1e-3:
            best, cost = t, v
    return best, cost


def plan_all_risk(df, pool, pred_col="demand_mw", seed=0, **opts):
    """Same input and output as planner_risk.plan_all_risk. pool: ErrorPool, ResidPool, or the error table itself.
    `seed`, S and local_search of the old planner are accepted and ignored (all past days are used, fixed seed).
    `scale` is used: chosen 1.1 on validation (the old planner needed 1.3)."""
    o = {**DEFAULT, **{k: v for k, v in opts.items() if k in DEFAULT}}
    if not isinstance(pool, ErrorPool):
        pool = ErrorPool(pool)
    df = df.sort_values(["window_id", "grid_station", "feeder_id", "hour"]).copy()

    def one(g):
        fl = list(g["feeder_id"].unique())
        P = g[pred_col].values.reshape(len(fl), 24).astype(float)
        A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values.astype(float)
        fw = g.groupby("feeder_id", sort=False)[["priority_weight", "critical"]].first().loc[fl]
        E, q = pool.scenarios(P, fl, g["date"].iloc[0], **o)
        s, _ = plan_station_next(P, A, fw["priority_weight"].values.astype(float),
                                 fw["critical"].values.astype(int), E, q, **o)
        return s.ravel()

    # station-days do not depend on each other, but threads are slower here (memory allocation)
    df["shed"] = np.concatenate([one(g) for _, g in df.groupby(["window_id", "grid_station"], sort=False)])
    return df
