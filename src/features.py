"""Feature building for FEEDER-24.

Every example is built the way the test works: 7 days of history -> 1 target day.
  train: a sliding window over every day of the training period
  test:  the 15 given windows
The same code (panel -> features) runs on both, so train and test features mean the same thing.

Run:  python src/features.py   -> dataset/processed/features/{train,test}_{b,a}.parquet
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "dataset" / "processed"
FEAT = PROC / "features"
# models/ = version 5 (made by experiments/v5/build.py). The competition version stays in submissions/sub4/.
# Its training scripts (train_b, train_a, train_a_hourly, tune_c, tune_c_risk) write to RETRAIN, never to models/.
SUB4 = ROOT / "submissions" / "sub4" / "models"
RETRAIN = ROOT / "experiments" / "sub4_retrain" / "models"

HIST = 7
WVARS = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
CATS = {"residential": 0, "commercial": 1, "industrial": 2, "mixed": 3}
LOSS = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


@dataclass
class Panel:
    """All arrays for N target days x F feeders."""
    target_date: pd.DatetimeIndex      # (N,)
    window_id: np.ndarray              # (N,)  -1 for train
    L: np.ndarray                      # (N,F,7,24) history demand, NaN = not trusted
    SHED: np.ndarray                   # (N,F,7,24) shed minutes
    OFF: np.ndarray                    # (N,F,7,24) 1 if off (zero reading)
    TRIPC: np.ndarray                  # (N,F,7,4) trip starts per block
    VOLT: np.ndarray                   # (N,F,7,24) voltage when on
    WH: np.ndarray                     # (N,7,24,V) history weather
    WT: np.ndarray                     # (N,24,V) target-day weather
    COMP: np.ndarray                   # (N,F) complaints snapshot (NaN if unknown)
    Y: np.ndarray | None = None        # (N,F,24) demand on target day
    YA: np.ndarray | None = None       # (N,F,4) trip labels on target day


# ----------------------------------------------------------------------------- cubes
def _cube(df, value, fidx, didx, D, F, fill=np.nan):
    arr = np.full((F, D, 24), fill, dtype=float)
    ok = df["date"].isin(didx.index)
    d = df[ok]
    arr[d["feeder_id"].map(fidx).values, d["date"].map(didx).values, d["hour"].values] = d[value].values
    return arr


def _trip_cube(trips, fidx, didx, D, F):
    arr = np.zeros((F, D, 4))
    t = trips.assign(date=trips["trip_time"].dt.normalize(), block=trips["trip_time"].dt.hour // 6)
    t = t[t["date"].isin(didx.index)]
    np.add.at(arr, (t["feeder_id"].map(fidx).values, t["date"].map(didx).values, t["block"].values), 1)
    return arr


def _weather_cube(w, didx, D):
    arr = np.full((D, 24, len(WVARS)), np.nan)
    w = w[w["date"].isin(didx.index)]
    arr[w["date"].map(didx).values, w["hour"].values] = w[WVARS].values
    return arr


def train_panel(proc: Path = PROC) -> Panel:
    feeders = pd.read_parquet(proc / "feeders.parquet")
    m = pd.read_parquet(proc / "train" / "meter.parquet")
    w = pd.read_parquet(proc / "train" / "weather.parquet")
    trips = pd.read_parquet(proc / "train" / "trips.parquet")
    ta = pd.read_parquet(proc / "train" / "task_a.parquet")

    fl = feeders["feeder_id"].tolist()
    fidx = pd.Series(range(len(fl)), index=fl)
    dates = pd.date_range("2025-03-01", "2026-06-30", freq="D")
    didx = pd.Series(range(len(dates)), index=dates)
    F, D = len(fl), len(dates)

    dem = _cube(m, "demand", fidx, didx, D, F)
    shed = _cube(m, "shed_min", fidx, didx, D, F, 0.0)
    off = _cube(m.assign(o=m["is_off"].astype(float)), "o", fidx, didx, D, F, 0.0)
    volt = _cube(m.assign(v=m["voltage_kv"].where(m["load"] > 0)), "v", fidx, didx, D, F)
    tc = _trip_cube(trips, fidx, didx, D, F)
    wc = _weather_cube(w, didx, D)

    comp = np.full((F, D), np.nan)
    c = ta[ta["block"] == 0]
    comp[c["feeder_id"].map(fidx).values, c["date"].map(didx).values] = c["complaints_prev"].values
    ya = np.full((F, D, 4), np.nan)
    ya[ta["feeder_id"].map(fidx).values, ta["date"].map(didx).values, ta["block"].values] = ta["trip"].values
    # F40 did not exist before it was commissioned: its labels there are not real
    for f, start in zip(feeders["feeder_id"], feeders["commissioned"]):
        ya[fidx[f], dates < start] = np.nan

    idx = np.arange(HIST, D)
    sl = lambda a: np.stack([a[:, d - HIST:d] for d in idx])          # (N,F,7,...)
    return Panel(
        target_date=dates[idx], window_id=np.full(len(idx), -1),
        L=sl(dem), SHED=sl(shed), OFF=sl(off), TRIPC=sl(tc), VOLT=sl(volt),
        WH=np.stack([wc[d - HIST:d] for d in idx]), WT=wc[idx],
        COMP=comp[:, idx].T, Y=dem[:, idx].transpose(1, 0, 2), YA=ya[:, idx].transpose(1, 0, 2))


def test_panel(res: dict, feeders: pd.DataFrame) -> Panel:
    """res = output of clean.clean_folder() on a test-style folder."""
    m, w, trips = res["meter"], res["weather"], res["trips"]
    tb, ta = res["task_b"], res["task_a"]
    fl = feeders["feeder_id"].tolist()
    fidx = pd.Series(range(len(fl)), index=fl)
    F = len(fl)
    tgt = tb.groupby("window_id")["date"].first().sort_index()
    Ls, SH, OF, TC, VO, WH, WT, CO = [], [], [], [], [], [], [], []
    for wid, td in tgt.items():
        dates = pd.date_range(td - pd.Timedelta(days=HIST), td, freq="D")
        didx = pd.Series(range(len(dates)), index=dates)
        mm = m[m["window_id"] == wid]
        D = len(dates)
        Ls.append(_cube(mm, "demand", fidx, didx, D, F)[:, :HIST])
        SH.append(_cube(mm, "shed_min", fidx, didx, D, F, 0.0)[:, :HIST])
        OF.append(_cube(mm.assign(o=mm["is_off"].astype(float)), "o", fidx, didx, D, F, 0.0)[:, :HIST])
        VO.append(_cube(mm.assign(v=mm["voltage_kv"].where(mm["load"] > 0)), "v", fidx, didx, D, F)[:, :HIST])
        TC.append(_trip_cube(trips[trips["window_id"] == wid], fidx, didx, D, F)[:, :HIST])
        wc = _weather_cube(w[w["window_id"] == wid], didx, D)
        WH.append(wc[:HIST]); WT.append(wc[HIST])
        c = ta[ta["window_id"] == wid].groupby("feeder_id")["complaints_prev"].first()
        CO.append(c.reindex(fl).values.astype(float))
    return Panel(target_date=pd.DatetimeIndex(tgt.values), window_id=tgt.index.values,
                 L=np.stack(Ls), SHED=np.stack(SH), OFF=np.stack(OF), TRIPC=np.stack(TC),
                 VOLT=np.stack(VO), WH=np.stack(WH), WT=np.stack(WT), COMP=np.stack(CO))


# ----------------------------------------------------------------------------- features
def _profile_fill(a: np.ndarray) -> np.ndarray:
    """Fill NaN hours of (..., 24) day profiles from neighbouring hours (wraps midnight)."""
    sh = a.shape
    flat = a.reshape(-1, 24)
    df = pd.DataFrame(np.concatenate([flat, flat, flat], axis=1))
    out = df.interpolate(axis=1, limit_area="inside").values[:, 24:48]
    return out.reshape(sh)


def _nan(fn, a, axis):
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fn(a, axis=axis)


def features_b(p: Panel, feeders: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """One row per target day x feeder x hour."""
    N, F = p.L.shape[:2]
    L = p.L
    med = _profile_fill(_nan(np.nanmedian, L, 2))           # (N,F,24) same-hour median of 7 days
    mean = _nan(np.nanmean, L, 2)
    std = _nan(np.nanstd, L, 2)
    mx = _nan(np.nanmax, L, 2)
    mn = _nan(np.nanmin, L, 2)
    valid = np.isfinite(L).sum(2) / HIST
    level = _nan(np.nanmean, med, 2)                          # (N,F) feeder level
    lev1 = _nan(np.nanmean, L[:, :, -1], 2)
    lev3 = _nan(np.nanmean, L[:, :, -3:].reshape(N, F, -1), 2)
    lev4 = _nan(np.nanmean, L[:, :, :4].reshape(N, F, -1), 2)
    peak = _nan(np.nanmax, med, 2)
    lag1 = np.where(np.isfinite(L[:, :, -1]), L[:, :, -1], med)
    lag2 = np.where(np.isfinite(L[:, :, -2]), L[:, :, -2], med)
    lag7 = np.where(np.isfinite(L[:, :, 0]), L[:, :, 0], med)
    last = lag1[:, :, 23]
    shed_frac = (p.SHED > 0).mean(2)
    shed_hours = p.SHED.sum((2, 3)) / 60
    off_hours = p.OFF.sum((2, 3))
    trips7 = p.TRIPC.sum((2, 3))
    trips1 = p.TRIPC[:, :, -1].sum(2)
    volt = _nan(np.nanmean, p.VOLT.reshape(N, F, -1), 2)

    WT, WH = p.WT, p.WH
    wh_hour = WH.mean(1)                                      # (N,24,V) same hour, 7-day mean
    t = WT[..., 0]
    tmax, tmean = t.max(1), t.mean(1)
    htmean = WH[..., 0].mean((1, 2))
    htmax = WH[..., 0].max(2).mean(1)

    cal = cal.set_index("date")
    td = p.target_date
    hol = cal["is_holiday"].reindex(td).fillna(0).values
    ram = cal["ramadan"].reindex(td).fillna(0).values

    st = feeders.copy()
    st["cat"] = st["category"].map(CATS)
    st["loss"] = st["loss_band"].map(LOSS)
    st["gs"] = st["grid_station"].str[2:].astype(int)

    n_i, f_i, h_i = np.meshgrid(np.arange(N), np.arange(F), np.arange(24), indexing="ij")
    n_i, f_i, h_i = n_i.ravel(), f_i.ravel(), h_i.ravel()
    lv = level[n_i, f_i]
    g = lambda a: a[n_i, f_i, h_i]
    nf = lambda a: a[n_i, f_i]
    nh = lambda a: a[n_i, h_i]
    with np.errstate(all="ignore"):
        df = pd.DataFrame({
            "window_id": p.window_id[n_i], "date": td[n_i], "feeder_id": feeders["feeder_id"].values[f_i],
            "hour": h_i,
            # history
            "med7": g(med), "mean7": g(mean), "std7": g(std), "max7": g(mx), "min7": g(mn),
            "lag1": g(lag1), "lag2": g(lag2), "lag7": g(lag7), "valid7": g(valid),
            "level7": lv, "level1": nf(lev1), "peak7": nf(peak), "last_val": nf(last),
            "trend": nf(lev3) / nf(lev4),
            "med7_rel": g(med) / lv, "lag1_rel": g(lag1) / lv, "lag7_rel": g(lag7) / lv,
            "max7_rel": g(mx) / lv, "level1_rel": nf(lev1) / lv, "peak_rel": nf(peak) / lv,
            "shed_frac_h": g(shed_frac), "shed_hours7": nf(shed_hours), "off_hours7": nf(off_hours),
            "trips7": nf(trips7), "trips1": nf(trips1), "volt7": nf(volt),
            # weather (target day)
            **{f"w_{v}": nh(WT[..., i]) for i, v in enumerate(WVARS)},
            **{f"w_{v}_diff": nh(WT[..., i] - wh_hour[..., i]) for i, v in enumerate(WVARS[:2])},
            "w_tmax": tmax[n_i], "w_tmean": tmean[n_i],
            "w_tmean_diff": (tmean - htmean)[n_i], "w_tmax_diff": (tmax - htmax)[n_i],
            # calendar
            "dow": td.dayofweek.values[n_i], "month": td.month.values[n_i],
            "holiday": hol[n_i], "ramadan": ram[n_i],
            # feeder
            "cat": st["cat"].values[f_i], "gs": st["gs"].values[f_i], "critical": st["critical"].values[f_i],
            "capacity": st["capacity_mw"].values[f_i], "age": st["transformer_age_years"].values[f_i],
            "loss": st["loss"].values[f_i], "weight": st["priority_weight"].values[f_i],
            "level_cap": lv / st["capacity_mw"].values[f_i],
        })
    if p.Y is not None:
        df["y"] = g(p.Y)
    return df


def features_a(p: Panel, fb: pd.DataFrame) -> pd.DataFrame:
    """One row per target day x feeder x block. Built from the B features + trip history.
    Predicted demand per block is added later (needs the Task B model)."""
    N, F = p.L.shape[:2]
    b = fb.assign(block=fb["hour"] // 6)
    # window_id is part of every key: two windows may share a target day
    agg = b.groupby(["window_id", "date", "feeder_id", "block"], sort=False).agg(
        med7_bmax=("med7", "max"), max7_bmax=("max7", "max"),
        w_temp_bmax=("w_temp_c", "max"), w_wind_bmax=("w_wind_kmh", "max"), w_rain_bsum=("w_rain_mm", "sum"),
        w_hum_bmean=("w_humidity", "mean"), shed_frac_b=("shed_frac_h", "mean"),
    ).reset_index()
    lead = ["date", "feeder_id", "block", "window_id"]
    agg = agg[lead + [c for c in agg.columns if c not in lead]]     # keep the column order used in training
    first = b[b["hour"] == 0].drop(columns=["hour", "y"], errors="ignore")
    keep = ["window_id", "date", "feeder_id", "level7", "peak7", "level_cap", "trend", "shed_hours7", "off_hours7",
            "trips7", "trips1", "volt7", "w_tmax", "w_tmean", "w_tmax_diff", "dow", "month", "holiday",
            "cat", "gs", "critical", "capacity", "age", "loss", "weight"]
    a = agg.merge(first[keep], on=["window_id", "date", "feeder_id"], how="left")
    a["peak_cap"] = a["max7_bmax"] / a["capacity"]

    n_i, f_i, b_i = np.meshgrid(np.arange(N), np.arange(F), np.arange(4), indexing="ij")
    tb7 = p.TRIPC.sum(2)                         # (N,F,4) trips in this block over 7 days
    # improvement round: more trip-history clues
    flat = p.TRIPC.reshape(N, F, HIST * 4)       # 28 history blocks, oldest first
    has = flat > 0
    last = np.where(has.any(2), HIST * 4 - 1 - np.argmax(has[:, :, ::-1], axis=2), -1)   # index of last trip block
    since = np.where(last >= 0, HIST * 4 - last, 40)                                      # blocks before target day
    off1 = p.OFF[:, :, -1].sum(2)                 # zero-reading hours yesterday
    vmin = _nan(np.nanmin, p.VOLT.reshape(N, F, -1), 2)
    extra = pd.DataFrame({
        "window_id": p.window_id[n_i.ravel()], "date": p.target_date[n_i.ravel()], "feeder_id": fb["feeder_id"].unique()[f_i.ravel()],
        "block": b_i.ravel(), "trips7_b": tb7[n_i, f_i, b_i].ravel(),
        "complaints": p.COMP[n_i, f_i].ravel(),
        "trips1_b": p.TRIPC[:, :, -1][n_i, f_i, b_i].ravel(),           # same block yesterday
        "trips3": p.TRIPC[:, :, -3:].sum((2, 3))[n_i, f_i].ravel(),     # last 3 days
        "trip_days7": (p.TRIPC.sum(3) > 0).sum(2)[n_i, f_i].ravel(),    # days with a trip
        "blocks_since_trip": (since[n_i, f_i] + b_i).ravel(),            # up to the target block
        "off_hours1": off1[n_i, f_i].ravel(),
        "volt7_min": vmin[n_i, f_i].ravel(),
    })
    if p.YA is not None:
        extra["y"] = p.YA[n_i, f_i, b_i].ravel()
    return a.merge(extra, on=["window_id", "date", "feeder_id", "block"], how="left")


# ----------------------------------------------------------------------------- validation folds
FOLDS = {
    # same season as the test (Jul-Oct); train on everything else, 7-day gap on each side
    "A_JulOct2025": (("2025-07-01", "2025-10-31"), ("2025-06-23", "2025-11-08")),
    # most recent data, pure forward: train only on the past
    "B_MayJun2026": (("2026-05-01", "2026-06-30"), ("2026-04-23", "2026-12-31")),
}


def fold_masks(dates: pd.Series) -> dict:
    out = {}
    for name, ((v0, v1), (x0, x1)) in FOLDS.items():
        val = (dates >= v0) & (dates <= v1)
        excl = (dates >= x0) & (dates <= x1)
        if name.startswith("B"):
            excl = dates >= x0
        out[name] = (~excl & ~val, val)
    return out


def main():
    from clean import clean_folder, load_static  # noqa
    FEAT.mkdir(parents=True, exist_ok=True)
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")

    p = train_panel()
    fb = features_b(p, feeders, cal)
    fa = features_a(p, fb)
    fb.to_parquet(FEAT / "train_b.parquet", index=False)
    fa.to_parquet(FEAT / "train_a.parquet", index=False)
    print("train B:", fb.shape, " rows with target:", int(fb["y"].notna().sum()))
    print("train A:", fa.shape, " rows with label:", int(fa["y"].notna().sum()))

    res = {k: pd.read_parquet(PROC / "test" / f"{k}.parquet")
           for k in ["meter", "weather", "trips", "task_a", "task_b"]}
    pt = test_panel(res, feeders)
    tb = features_b(pt, feeders, cal)
    ta = features_a(pt, tb)
    tb.to_parquet(FEAT / "test_b.parquet", index=False)
    ta.to_parquet(FEAT / "test_a.parquet", index=False)
    print("test B:", tb.shape, " test A:", ta.shape)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
