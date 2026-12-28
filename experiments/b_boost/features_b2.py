"""Features for the boosted Task B forecast. Same code for the training folder and any test-style folder.

    tab  = repair(meter, weather, calendar, feeders, M)      rebuilt demand per hour (history input)
    pan  = train_windows(...) or test_windows(...)           7 days of history + 1 target day
    fb   = features(pan, M, feeders)                         one row per window x feeder x hour

All history features use only the 7 days before the target day. M (normal_model.NormalModel) holds what
was learned from training days. The target day itself gives only the weather forecast and the calendar.
"""
from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from features import _cube  # noqa: E402
from normal_model import CATS, NormalModel, month_time, rebuild  # noqa: E402

HIST = 7
WV = ["temp_c", "humidity", "cloud_pct", "wind_kmh", "rain_mm"]
UNLOGGED = (-1.1, -0.40)        # log(reading / usual) in this range with nothing in the logs = off for half an hour
# how far level and solar size may be from the long-run line (standard deviations). Flat optimum: 0.005 to 0.02 changes RMSE by under 0.002
SD_LEVEL, SD_SOLAR = 0.01, 0.03
JUMP = 0.15                     # log level change that counts as a rearranged feeder


# ----------------------------------------------------------------------------- hour table
def _run_before(off: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Off hours in a row just before each row. start = first row of a feeder (or window)."""
    k, run = np.zeros(len(off)), 0
    for i in range(len(off)):
        if start[i]:
            run = 0
        k[i] = run
        run = run + 1 if off[i] else 0
    return k


def repair(m: pd.DataFrame, w: pd.DataFrame, cal: pd.DataFrame, feeders: pd.DataFrame, M: NormalModel) -> pd.DataFrame:
    """rebuild() + find half-hour outages that are missing from the logs.
    They show as a reading near half of the usual demand; the hours after them carry the pick-up."""
    keys = ["window_id", "feeder_id"] if "window_id" in m.columns else ["feeder_id"]
    wk = ["window_id", "ts"] if "window_id" in m.columns else ["ts"]
    m = rebuild(m)
    x = m[keys + ["ts", "date", "hour"]].merge(w[wk + WV[:3]], on=wk, how="left")
    c = cal.set_index("date")
    f = x["feeder_id"].map({f: i for i, f in enumerate(feeders["feeder_id"])}).values
    use, sun = M.parts(f, x["hour"].values, x["date"].dt.dayofweek.values,
                       c["is_holiday"].reindex(x["date"]).fillna(0).values, c["ramadan"].reindex(x["date"]).fillna(0).values,
                       x["temp_c"].values, x["humidity"].values, x["cloud_pct"].values, x["date"].dt.dayofyear.values)
    lv, so = M.priors(f, month_time(x["date"]))
    base = np.exp(lv) * np.maximum(use - so * sun, 0.1 * use)
    r = pd.Series(np.log(m["demand_full"].clip(lower=1e-3).values / base))
    g = r.groupby([m[k] for k in keys])
    if "window_id" in m.columns:
        med = g.transform("median")
    else:                                                    # train: past week only
        med = g.transform(lambda s: s.rolling(168, min_periods=24).median()).fillna(0)
    d = r - med
    hit = d.between(*UNLOGGED) & (m["on_share"] > 0.99) & m["demand_full"].notna()
    m["unlogged"] = hit
    m.loc[hit, "on_share"] = 0.5
    off = (m["on_share"] <= 0.501) | m["is_off"]
    first = (m[keys].ne(m[keys].shift())).any(axis=1).values
    m["k_off"] = np.minimum(_run_before(off.values, first), 3)
    m["demand_full"] = (m["load_mw"] / (m["on_share"].clip(lower=0.1) * (1 + 0.12 * m["k_off"]))).where(m["demand_full"].notna())
    m["trusted"] = m["demand"].notna() & (m["k_off"] == 0) & ~hit
    return m


# ----------------------------------------------------------------------------- windows
@dataclass
class Windows:
    date: pd.DatetimeIndex       # (N,) target days
    window_id: np.ndarray        # (N,) -1 for train
    H: np.ndarray                # (N,F,7,24) rebuilt history demand
    OK: np.ndarray               # (N,F,7,24) 1 = full trusted hour, 0.6 = rebuilt
    W: np.ndarray                # (N,8,24,5) weather, last day = target day
    HOL: np.ndarray              # (N,8)
    RAM: np.ndarray              # (N,8)
    Y: np.ndarray | None = None      # (N,F,24) demand column of clean.py on the target day (training target of src)
    YC: np.ndarray | None = None     # (N,F,24) same, without pick-up and unlogged outages
    YF: np.ndarray | None = None     # (N,F,24) rebuilt demand (all hours with a usable reading)


def _wcube(w, didx):
    arr = np.full((len(didx), 24, len(WV)), np.nan)
    w = w[w["date"].isin(didx.index)]
    arr[w["date"].map(didx).values, w["hour"].values] = w[WV].values
    return arr


def _flags(cal, dates):
    c = cal.set_index("date")
    return (c["is_holiday"].reindex(dates).fillna(0).values.astype(float),
            c["ramadan"].reindex(dates).fillna(0).values.astype(float))


def _cubes(tab, didx, feeders):
    fl = feeders["feeder_id"].tolist()
    fidx, F, D = pd.Series(range(len(fl)), index=fl), len(fl), len(didx)
    t = tab.assign(ok=np.where(tab["trusted"], 1.0, 0.6), yc=tab["demand"].where(tab["trusted"]))
    return {c: _cube(t, c, fidx, didx, D, F) for c in ["demand_full", "ok", "demand", "yc"]}


def train_windows(tab, w, cal, feeders) -> Windows:
    dates = pd.date_range(tab["date"].min(), tab["date"].max(), freq="D")
    didx = pd.Series(range(len(dates)), index=dates)
    C, wc, (hol, ram) = _cubes(tab, didx, feeders), _wcube(w, didx), _flags(cal, dates)
    idx = np.arange(HIST, len(dates))
    sl = lambda a: np.stack([a[:, d - HIST:d] for d in idx])
    s8 = lambda a: np.stack([a[d - HIST:d + 1] for d in idx])
    tg = lambda a: a[:, idx].transpose(1, 0, 2)
    return Windows(dates[idx], np.full(len(idx), -1), sl(C["demand_full"]), sl(C["ok"]), s8(wc), s8(hol), s8(ram),
                   tg(C["demand"]), tg(C["yc"]), tg(C["demand_full"]))


def test_windows(tab, w, cal, feeders, target_days: pd.Series) -> Windows:
    """target_days: window_id -> target date."""
    out = []
    for wid, td in target_days.sort_index().items():
        dates = pd.date_range(td - pd.Timedelta(days=HIST), td, freq="D")
        didx = pd.Series(range(8), index=dates)
        C = _cubes(tab[tab["window_id"] == wid], didx, feeders)
        out.append((C["demand_full"][:, :HIST], C["ok"][:, :HIST], _wcube(w[w["window_id"] == wid], didx), *_flags(cal, dates)))
    td = target_days.sort_index()
    return Windows(pd.DatetimeIndex(td.values), td.index.values, *[np.stack(a) for a in zip(*out)])


# ----------------------------------------------------------------------------- formula forecast + features
def window_fit(p: Windows, M: NormalModel):
    """Per window and feeder: current level and solar size from 7 days of history, pulled towards the
    long-run line. Weighted least squares on relative errors with 2 unknowns.
    Returns use, sun (N,F,8,24), level (N,F), solar (N,F) and the history residuals (N,F,7,24)."""
    N, F = p.H.shape[:2]
    d8 = p.date.values[:, None] + (np.arange(8) - 7) * np.timedelta64(1, "D")
    dd = pd.DatetimeIndex(d8.ravel())
    dow, doy = dd.dayofweek.values.reshape(N, 8), dd.dayofyear.values.reshape(N, 8)
    ax = lambda a: a[:, None, :, None]
    W = p.W[:, None]
    use, sun = M.parts(np.arange(F)[None, :, None, None], np.arange(24)[None, None, None, :], ax(dow), ax(p.HOL), ax(p.RAM),
                       W[..., 0], W[..., 1], W[..., 2], ax(doy))
    l0, s0 = M.priors(np.arange(F)[None], month_time(p.date)[:, None])
    L0, s0 = np.array(np.broadcast_to(np.exp(l0), (N, F))), np.broadcast_to(s0, (N, F))
    # a level far from the long-run line = the feeder was rearranged: start from the history level instead
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        jump = np.nanmedian((p.H / (L0[..., None, None] * np.maximum(use - s0[..., None, None] * sun, 0.1 * use)[:, :, :7])
                             ).reshape(N, F, -1), 2)
    far = np.isfinite(jump) & (np.isfinite(p.H).sum((2, 3)) >= 24) & (np.abs(np.log(jump)) > JUMP)
    L0 = np.where(far, L0 * jump, L0)
    sd_l, sd_s = np.where(far, 0.05, SD_LEVEL), np.where(far, 0.3, SD_SOLAR)
    # error of each hour as a share of the use: (y - L x use + q x sun) / (L0 x use), prior L ~ L0, q ~ s0 x L0
    U, Q = use[:, :, :7], sun[:, :, :7]
    l4, s4 = L0[..., None, None], s0[..., None, None]
    ok = np.isfinite(p.H) & np.isfinite(U)
    wt = np.where(ok, np.nan_to_num(p.OK, nan=0.0), 0.0) ** 0.5
    z = np.where(ok, np.clip((np.nan_to_num(p.H) - l4 * (U - s4 * Q)) / (l4 * U), -0.25, 0.25), 0) * wt   # clip = robust
    a, b = wt / l4, -np.nan_to_num(Q / U) * wt / l4
    # hours are correlated: about 6 hours carry the information of 1
    k = 1 / (0.06 ** 2 * 6)
    s = lambda q: q.sum((2, 3))
    pl, ps = 1 / (sd_l * L0) ** 2, 1 / (sd_s * L0) ** 2
    A, B, C = k * s(a * a) + pl, k * s(a * b), k * s(b * b) + ps
    g1, g2 = k * s(a * z), k * s(b * z)
    det = A * C - B * B
    dL, dq = (C * g1 - B * g2) / det, (A * g2 - B * g1) / det
    L = L0 + dL
    sol = (s0 * L0 + dq) / L
    norm = L[..., None, None] * np.maximum(use - sol[..., None, None] * sun, 0.1 * use)
    r = np.where(ok, (p.H - norm[:, :, :7]) / (L[..., None, None] * U), np.nan)      # history errors, share of the use
    return dict(use=use, sun=sun, norm=norm, L=L, L0=L0, sol=sol, s0=s0, r=r)


def features(p: Windows, M: NormalModel, feeders: pd.DataFrame) -> pd.DataFrame:
    N, F = p.H.shape[:2]
    Z = window_fit(p, M)
    r, norm = Z["r"], Z["norm"]
    n_i, f_i, h_i = (a.ravel() for a in np.meshgrid(np.arange(N), np.arange(F), np.arange(24), indexing="ij"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same_h = np.nanmean(r, 2)                               # (N,F,24)
        near = np.nanmean(np.stack([np.roll(same_h, s, 2) for s in (-1, 0, 1)]), 0)
        last_h = pd.DataFrame(r[:, :, -1].reshape(-1, 24)).ffill(axis=1).values[:, -1].reshape(N, F)
        last3 = np.nanmean(r[:, :, -1, 21:], 2)
        day1 = np.nanmean(r[:, :, -1], 2)
        resid7 = np.nanmean(r.reshape(N, F, -1), 2)
        sd7 = np.nanstd(r.reshape(N, F, -1), 2)
        hist_mean = np.nanmean(p.H, 2)
    g = lambda a: a[n_i, f_i, h_i]
    nf = lambda a: a[n_i, f_i]
    wt = p.W[:, 7]
    cat = feeders["category"].map(CATS).values
    td = p.date
    df = pd.DataFrame({
        "window_id": p.window_id[n_i], "date": td[n_i], "feeder_id": feeders["feeder_id"].values[f_i], "hour": h_i,
        "base": g(norm[:, :, 7]), "use": g(Z["use"][:, :, 7]) * nf(Z["L"]), "sun": g(Z["sun"][:, :, 7]) * nf(Z["L"] * Z["sol"]),
        "r_hour": g(same_h), "r_near": g(near), "r_last": nf(last_h), "r_last3": nf(last3), "r_day1": nf(day1),
        "r_mean": nf(resid7), "r_sd": nf(sd7), "lvl_dev": nf(Z["L"] / Z["L0"]) - 1, "sol": nf(Z["sol"]),
        "sol_dev": nf(Z["sol"] - Z["s0"]), "n_hist": nf(np.isfinite(r).sum((2, 3))),
        "hist_rel": g(hist_mean) / g(norm[:, :, 7]),
        **{f"w_{v}": wt[n_i, h_i, i] for i, v in enumerate(WV)}, "w_tmax": wt[..., 0].max(1)[n_i],
        "dow": td.dayofweek.values[n_i], "doy": td.dayofyear.values[n_i], "holiday": p.HOL[:, 7][n_i], "ramadan": p.RAM[:, 7][n_i],
        "cat": cat[f_i], "feeder_idx": f_i,
    })
    for n, a in [("y", p.Y), ("y_clean", p.YC), ("y_full", p.YF)]:
        if a is not None:
            df[n] = g(a)
    return df
