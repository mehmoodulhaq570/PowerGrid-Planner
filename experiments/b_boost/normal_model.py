"""Rebuilt demand + "normal demand" model (Task B boost).

1. rebuild(): real demand for every hour with a usable reading. The meter follows
       load = demand x (share of the hour on) x (1 + 0.12 x min(k, 3)),
   k = hours in a row just before with the feeder on for half the hour or less.
2. NormalModel: small formula model of demand with 5 parts, fitted with torch, used with numpy only:
       demand = level x (use - solar)
       use    = (base(feeder, hour) + cool(feeder, hour) x heat_degrees x humidity + warm(feeder, hour) x cold_degrees)
                x day_type(category, weekday, hour) x holiday x ramadan
       solar  = rooftop solar of the feeder (grows with time) x sun(hour, season) x (1 - cloud part)
   It gives the usual demand for any hour and weather, so 7 days of history can be compared like for like.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MIN_SHARE = 0.1          # hours with the feeder on for less than this are not rebuilt (too noisy)
CATS = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}


# ----------------------------------------------------------------------------- rebuild
def rebuild(m: pd.DataFrame) -> pd.DataFrame:
    """m = cleaned meter table. Adds demand_full (rebuilt), on_share, k_off and
    trusted (feeder on all hour, no pick-up, good reading: the training target)."""
    keys = ["window_id", "feeder_id"] if "window_id" in m.columns else ["feeder_id"]
    m = m.sort_values(keys + ["ts"]).reset_index(drop=True)
    on = (1 - m["off_min"] / 60).clip(0, 1)
    off = ((on <= 0.501) | m["is_off"]).astype(int)
    g = [m[k] for k in keys]
    run_id = (off != off.groupby(g).shift(1)).cumsum()
    run = off.groupby(g + [run_id]).cumsum() * off
    k = run.groupby(g).shift(1).fillna(0).clip(upper=3)
    bad = m["is_missing"] | m["is_off"] | m["is_stuck"] | m["is_outlier"] | m["is_rearranged"] | (on < MIN_SHARE)
    m["on_share"], m["k_off"] = on, k
    m["demand_full"] = (m["load_mw"] / (on.clip(lower=MIN_SHARE) * (1 + 0.12 * k))).where(~bad)
    m["trusted"] = m["demand"].notna() & (k == 0)
    return m


def _lines(V, n, cats, noise, sd_slope):
    """Per feeder (value at month 0, change per month). Months count by their share of measured hours.
    A feeder with few months gets a slope close to the median slope of its category."""
    t = np.arange(V.shape[1]) + 0.5
    w = np.minimum(n / 500, 1) * (n > 100)
    out, prec = np.zeros((len(V), 2)), np.zeros(len(V))
    tm = np.zeros(len(V))
    for i in range(len(V)):
        if w[i].sum() == 0:
            continue
        tm[i] = np.average(t, weights=w[i])
        out[i, 0] = np.average(V[i], weights=w[i])                       # value at the mean month for now
        sxx = (w[i] * (t - tm[i]) ** 2).sum()
        prec[i] = sxx / noise ** 2
        out[i, 1] = (w[i] * (t - tm[i]) * V[i]).sum() / sxx if sxx > 0 else 0
    long = (w > 0).sum(1) >= 8
    for c in np.unique(cats):
        k = cats == c
        mid = np.median(out[k & long, 1]) if (k & long).any() else 0.0
        out[k, 1] = (prec[k] * out[k, 1] + mid / sd_slope ** 2) / (prec[k] + 1 / sd_slope ** 2)
    out[:, 0] -= out[:, 1] * tm
    return out.astype(np.float32)


def month_time(dates) -> np.ndarray:
    """Months since 2025-03-01 as a decimal number."""
    dt = pd.DatetimeIndex(dates)
    return np.asarray((dt.year - 2025) * 12 + dt.month - 3 + (dt.day - 1) / dt.days_in_month, dtype=float)


# ----------------------------------------------------------------------------- normal model
class NormalModel:
    def __init__(self, P: dict):
        self.P = P

    # ---- fit (torch is only needed here)
    @staticmethod
    def fit(d: pd.DataFrame, cats: np.ndarray, steps: int = 1000, seed: int = 0, verbose=False) -> "NormalModel":
        """d: rows with feeder (0..F-1), hour, dow, holiday, ramadan, temp, hum, cloud, doy, month_id, y, w."""
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)      # small ops: 1 thread is much faster
        F, C = len(cats), 4
        t = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt)
        f, h, dow = (t(d[c].values, torch.long) for c in ["feeder", "hour", "dow"])
        hol, ram, T, Hu, Cl, doy = (t(d[c].values) for c in ["holiday", "ramadan", "temp", "hum", "cloud", "doy"])
        mo = t(d["month_id"].values, torch.long)
        y, w = torch.log(t(d["y"].values)), t(d["w"].values)
        ct = t(cats, torch.long)
        c = ct[f]
        nM = int(mo.max()) + 1
        lvl0 = torch.zeros(F).scatter_reduce(0, f, y, "mean", include_self=False)
        par = dict(lvl=lvl0.clone(), mon=torch.zeros(F, nM),
                   base_c=torch.zeros(C, 24), base_f=torch.zeros(F, 24),
                   cool_c=torch.full((C, 24), -3.0), cool_f=torch.zeros(F, 24),
                   warm_c=torch.full((C, 24), -5.0), warm_f=torch.zeros(F),
                   tcool=torch.full((C,), 23.5), twarm=torch.full((C,), 12.0), pw=torch.zeros(C),
                   hum=torch.zeros(C, 24), dow_c=torch.zeros(C, 7, 24), dow_f=torch.zeros(F, 7),
                   hol=torch.zeros(C, 24), ram=torch.zeros(C, 24),
                   sun=t(np.exp(-((np.arange(24) - 12) / 3.0) ** 2)), sun_s=torch.zeros(24, 2), cl=torch.tensor([0.7, 0.0]),
                   sol=torch.full((F, nM), 0.1))
        for v in par.values():
            v.requires_grad_(True)
        opt = torch.optim.Adam([dict(params=[v for k, v in par.items() if k not in ("tcool", "twarm")], lr=0.03),
                                dict(params=[par["tcool"], par["twarm"]], lr=0.05)])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [0.06, 0.1], total_steps=steps, pct_start=0.2)
        n, B = len(y), 32768
        for i in range(steps):
            opt.zero_grad()
            j = torch.randint(0, n, (B,))                    # random mini-batch
            use, sun = NormalModel._parts(par, torch, c[j], f[j], h[j], dow[j], hol[j], ram[j], T[j], Hu[j], Cl[j], doy[j])
            net = (use - par["sol"][f[j], mo[j]] * sun).clamp(min=0.02)
            p = par["lvl"][f[j]] + torch.log(net) + par["mon"][f[j], mo[j]]
            e = (p - y[j]) * (net / use).detach().clamp(max=1.2)      # the noise is a share of the use, not of the net load
            loss = (w[j] * torch.where(e.abs() < 0.4, e ** 2, 0.8 * e.abs() - 0.16)).sum() / w[j].sum()
            reg = (1e-6 * sum((par[k] ** 2).sum() for k in ("base_f", "cool_f", "warm_f"))
                   + 1e-6 * (par["dow_c"] ** 2).sum() + 1e-5 * (par["dow_f"] ** 2).sum()
                   + 1e-6 * ((par["hol"] ** 2).sum() + (par["ram"] ** 2).sum()) + 1e-5 * (par["mon"] ** 2).sum()
                   + 1e-5 * ((par["sol"][:, 1:] - par["sol"][:, :-1]) ** 2).sum())
            (loss + reg).backward()
            opt.step()
            sched.step()
            if verbose and i % 100 == 99:
                print(i + 1, float(loss.detach()) ** 0.5, flush=True)
        P = {k: v.detach().numpy().astype(np.float32) for k, v in par.items()}
        # solar size and level move slowly: keep a straight line per feeder through the monthly values
        n_fm = np.zeros((F, nM))
        np.add.at(n_fm, (d["feeder"].values, d["month_id"].values), d["w"].values)
        P["sol_line"] = _lines(P["sol"], n_fm, cats, noise=0.03, sd_slope=0.010)
        P["lvl_line"] = _lines(P["mon"], n_fm, cats, noise=0.012, sd_slope=0.002)
        P["cats"] = np.asarray(cats)
        return NormalModel(P)

    @staticmethod
    def _parts(P, xp, c, f, h, dow, hol, ram, T, Hu, Cl, doy):
        """(use, sun): demand = exp(lvl) x (use - solar size x sun)."""
        sp = (lambda x: xp.nn.functional.softplus(x)) if hasattr(xp, "nn") else (lambda x: np.logaddexp(0, x))
        cdd = sp((T - P["tcool"][c]) * 2) / 2
        hdd = sp((P["twarm"][c] - T) * 2) / 2
        cdd = cdd * xp.exp(P["pw"][c] * xp.log1p(cdd))
        inner = (xp.exp(P["base_c"][c, h] + P["base_f"][f, h])
                 + xp.exp(P["cool_c"][c, h] + P["cool_f"][f, h]) * cdd * xp.exp(P["hum"][c, h] * (Hu - 50) / 50)
                 + xp.exp(P["warm_c"][c, h] + P["warm_f"][f]) * hdd)
        use = inner * xp.exp(P["dow_c"][c, dow, h] + P["dow_f"][f, dow] + P["hol"][c, h] * hol + P["ram"][c, h] * ram)
        a = 2 * np.pi * doy / 365.25
        sun = P["sun"][h] * (1 + P["sun_s"][h, 0] * xp.cos(a) + P["sun_s"][h, 1] * xp.sin(a))
        q = Cl / 100
        return use, sun * (1 - P["cl"][0] * q - P["cl"][1] * q * q)

    # ---- use (numpy)
    def parts(self, f, h, dow, hol, ram, T, Hu, Cl, doy):
        """(use, sun) in MW at the feeder's long-run level; inputs broadcast to one shape."""
        f, h, dow, hol, ram, T, Hu, Cl, doy = np.broadcast_arrays(f, h, dow, hol, ram, T, Hu, Cl, doy)
        P = self.P
        use, sun = self._parts(P, np, P["cats"][f], f, h, dow, hol, ram, T, Hu, Cl, doy)
        lv = np.exp(P["lvl"][f])
        return lv * use, lv * sun

    def priors(self, f, t):
        """Expected log level change and solar size of feeder f at time t (months)."""
        a, b = self.P["lvl_line"], self.P["sol_line"]
        return a[f, 0] + a[f, 1] * t, b[f, 0] + b[f, 1] * t

    def save(self, path: Path):
        np.savez_compressed(path, **self.P)

    @staticmethod
    def load(path: Path) -> "NormalModel":
        with np.load(path) as z:
            return NormalModel({k: z[k] for k in z.files})


def normal_table(m: pd.DataFrame, w: pd.DataFrame, feeders: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Training rows for NormalModel from the rebuilt meter table (train folder only)."""
    fidx = {f: i for i, f in enumerate(feeders["feeder_id"])}
    x = m[m["demand_full"].notna() & (m["demand_full"] > 0.02)]
    x = x.merge(w[["ts", "temp_c", "humidity", "cloud_pct"]], on="ts").merge(cal[["date", "is_holiday", "ramadan"]], on="date", how="left")
    return pd.DataFrame(dict(date=x["date"], feeder=x["feeder_id"].map(fidx), hour=x["hour"], dow=x["date"].dt.dayofweek,
                             holiday=x["is_holiday"].fillna(0), ramadan=x["ramadan"].fillna(0), temp=x["temp_c"],
                             hum=x["humidity"], cloud=x["cloud_pct"], doy=x["date"].dt.dayofyear,
                             month_id=(x["date"].dt.year - 2025) * 12 + x["date"].dt.month - 3,
                             y=x["demand_full"], w=np.where(x["on_share"] < 1, 0.6, 1.0)))
