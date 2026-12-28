"""Data cleaning for FEEDER-24.

Works on the train folder and on any test-style folder (with window_id).
Run:  python src/clean.py            -> cleans dataset/raw/{train,test} into dataset/processed/
See dataset/DATA_CLEANING.md for what each step does and why.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
OUT = ROOT / "dataset" / "processed"

PKT_OFFSET = pd.Timedelta(hours=5)   # meter ts is UTC, everything else is PKT
KW_HARD = 20.0                        # no real MW reading is above ~13, so >20 is always kW
CAP_MULT = 1.5                        # reading above 1.5 x capacity_mw is impossible in MW
KW_REGIME_MEDIAN = 50.0               # rolling median above this means the meter is in a kW period
SHORT_GAP = 2                         # gaps up to 2 hours are filled by a straight line
# F12 was split in Feb 2026: part of its area moved to the new feeder F40 (same station GS2).
# F12 + F40 after the split equals F12 before it. Old F12 level is not valid demand for today.
REARRANGED = {"F12": "2026-02-01"}

STATUS_ORDER = ["missing", "off", "partial", "pickup", "stuck", "outlier", "rearranged"]


# ----------------------------------------------------------------------------- helpers
def _keys(df: pd.DataFrame) -> list[str]:
    return ["window_id", "feeder_id"] if "window_id" in df.columns else ["feeder_id"]


def load_static(raw_root: Path = RAW):
    feeders = pd.read_csv(raw_root / "feeders.csv", parse_dates=["commissioned"])
    cal = pd.read_csv(raw_root / "calendar.csv", parse_dates=["date"])
    return feeders, cal


def expand_intervals(ev: pd.DataFrame, start: str, end: str, col: str) -> pd.DataFrame:
    """Turn (start, end) events into minutes per clock hour."""
    keys = _keys(ev)
    if ev.empty:                                   # a quiet week: no events logged at all
        return pd.DataFrame(columns=keys + ["ts", col])
    base = ev[keys].copy()
    st, en = ev[start], ev[end]
    h0 = st.dt.floor("h")
    parts = []
    max_h = int(np.ceil(((en - h0).dt.total_seconds() / 3600).max())) + 1
    for o in range(max_h):
        h = h0 + pd.Timedelta(hours=o)
        ov = (np.minimum(en, h + pd.Timedelta(hours=1)) - np.maximum(st, h)).dt.total_seconds() / 60
        p = base.assign(ts=h, **{col: ov})
        parts.append(p[p[col] > 0])
    out = pd.concat(parts, ignore_index=True)
    return out.groupby(keys + ["ts"], as_index=False)[col].sum()


# ----------------------------------------------------------------------------- logs
def clean_shedding(s: pd.DataFrame, rep: dict) -> pd.DataFrame:
    s = s.copy()
    if "type" not in s.columns:                    # informational only, so optional
        s["type"] = "scheduled"
    n0 = len(s)
    s = s.drop_duplicates()
    s["date"] = pd.to_datetime(s["date"], format="%d/%m/%Y", errors="coerce")
    s["start"] = s["date"] + pd.to_timedelta(s["start_time"] + ":00", errors="coerce")
    s["end"] = s["date"] + pd.to_timedelta(s["end_time"] + ":00", errors="coerce")
    bad = s[["start", "end"]].isna().any(axis=1)
    s = s[~bad]
    cross = s["end"] <= s["start"]
    s.loc[cross, "end"] += pd.Timedelta(days=1)
    s["hours"] = (s["end"] - s["start"]).dt.total_seconds() / 3600
    rep["shedding"] = dict(rows=n0, duplicates=int(n0 - len(s) - bad.sum()), unparsable=int(bad.sum()),
                           cross_midnight=int(cross.sum()),
                           half_hour_starts=int((s["start"].dt.minute == 30).sum()),
                           durations=s["hours"].value_counts().sort_index().to_dict())
    return s[_keys(s) + ["start", "end", "hours", "type"]].reset_index(drop=True)


def clean_trips(t: pd.DataFrame, rep: dict) -> pd.DataFrame:
    t = t.copy()
    if "cause" not in t.columns:                   # informational only, so optional
        t["cause"] = "unknown"
    n0 = len(t)
    t = t.drop_duplicates()
    t["trip_time"] = pd.to_datetime(t["trip_time"], errors="coerce")
    t["restored_time"] = pd.to_datetime(t["restored_time"], errors="coerce")
    bad = t[["trip_time", "restored_time"]].isna().any(axis=1) | (t["restored_time"] < t["trip_time"])
    t = t[~bad]
    t["cause"] = t["cause"].fillna("unknown")
    t["hours"] = (t["restored_time"] - t["trip_time"]).dt.total_seconds() / 3600
    rep["trips"] = dict(rows=n0, duplicates=int(n0 - len(t) - bad.sum()), invalid=int(bad.sum()),
                        cause=t["cause"].value_counts().to_dict(),
                        outage_hours_median=round(float(t["hours"].median()), 2))
    return t.reset_index(drop=True)


# ----------------------------------------------------------------------------- meter
def clean_meter(m: pd.DataFrame, feeders: pd.DataFrame, shed: pd.DataFrame, trips: pd.DataFrame,
                rep: dict) -> pd.DataFrame:
    keys = _keys(m)
    r = {}
    m = m.copy()
    r["rows_raw"] = len(m)
    m = m.drop_duplicates()
    r["exact_duplicates_dropped"] = r["rows_raw"] - len(m)
    m["ts"] = pd.to_datetime(m["ts"]) + PKT_OFFSET            # UTC -> PKT
    n = len(m)
    m = m.drop_duplicates(keys + ["ts"], keep="first")
    r["conflicting_duplicates_dropped"] = n - len(m)
    m = m.merge(feeders[["feeder_id", "grid_station", "capacity_mw"]], on="feeder_id", how="left")
    m = m.sort_values(keys + ["ts"]).reset_index(drop=True)

    # --- kW periods: decide per period (rolling median), not per single value
    nz = m["load"].where(m["load"] > 0)
    g = nz.groupby([m[k] for k in keys])
    roll = g.transform(lambda s: s.rolling(49, center=True, min_periods=5).median())
    prev_nz = g.transform(lambda s: s.ffill().shift(1))
    next_nz = g.transform(lambda s: s.bfill().shift(-1))
    regime = roll > KW_REGIME_MEDIAN
    is_kw = (m["load"] > KW_HARD) \
        | (regime & (m["load"] > CAP_MULT * m["capacity_mw"])) \
        | (regime & (m["load"] > 0) & (prev_nz > 100) & (next_nz > 100))
    m["kw_fixed"] = is_kw
    m["load_mw"] = np.where(is_kw, m["load"] / 1000.0, m["load"])
    r["kw_readings_fixed"] = int(is_kw.sum())
    r["kw_by_feeder"] = {
        f: {"n": int(len(d)), "until": str(d["ts"].max())}
        for f, d in m[is_kw].groupby("feeder_id")
    }

    # --- full hourly grid so missing hours are visible
    # train: from each feeder's first to last reading (F40 starts in 2026-02)
    # test: the full window for every feeder, so every window has 7 x 24 hours
    if "window_id" in m.columns:
        lo = m.groupby("window_id")["ts"].transform("min").dt.normalize()
        hi = lo + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
        m["_lo"], m["_hi"] = lo, hi
    else:
        m["_lo"] = m.groupby("feeder_id")["ts"].transform("min")
        m["_hi"] = m.groupby("feeder_id")["ts"].transform("max")
    grids = []
    for key, d in m.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        idx = pd.date_range(d["_lo"].iloc[0], d["_hi"].iloc[0], freq="h")
        gdf = pd.DataFrame({"ts": idx})
        for k, v in zip(keys, key):
            gdf[k] = v
        grids.append(gdf)
    grid = pd.concat(grids, ignore_index=True)
    m = grid.merge(m.drop(columns=["grid_station", "capacity_mw", "_lo", "_hi"]), on=keys + ["ts"], how="left")
    m = m.merge(feeders[["feeder_id", "grid_station", "capacity_mw"]], on="feeder_id", how="left")
    m["is_missing"] = m["load"].isna()
    m["kw_fixed"] = m["kw_fixed"].eq(True)
    r["missing_hours"] = int(m["is_missing"].sum())
    r["grid_hours"] = len(m)

    # --- shedding and trip minutes per hour
    sh = expand_intervals(shed, "start", "end", "shed_min")
    tr = expand_intervals(trips, "trip_time", "restored_time", "trip_min")
    for ev, col in [(sh, "shed_min"), (tr, "trip_min")]:
        m = m.merge(ev, on=keys + ["ts"], how="left") if len(ev) else m.assign(**{col: 0.0})
    m[["shed_min", "trip_min"]] = m[["shed_min", "trip_min"]].fillna(0.0)
    m["off_min"] = (m["shed_min"] + m["trip_min"]).clip(upper=60)

    # --- off hours: load 0 and voltage 0 = line was dead (shed, trip or unlogged outage)
    m["is_off"] = (~m["is_missing"]) & (m["load"] == 0)
    r["off_hours_zero_reading"] = int(m["is_off"].sum())
    r["off_hours_without_log"] = int((m["is_off"] & (m["off_min"] == 0)).sum())
    r["logged_full_off_but_reading"] = int(((m["off_min"] >= 60) & (m["load"] > 0)).sum())
    m["is_partial"] = (~m["is_off"]) & (m["off_min"] > 0)

    # --- pick-up: first hour back after a fully-off run of k hours
    full_off = (m["is_off"] | (m["off_min"] >= 60)).astype(int)
    gk = [m[k] for k in keys]
    block = (full_off != full_off.groupby(gk).shift(1)).cumsum()
    run = full_off.groupby(gk + [block]).cumsum() * full_off
    m["k_before"] = run.groupby(gk).shift(1).fillna(0).astype(int)
    m["is_pickup"] = (full_off == 0) & (m["k_before"] > 0)

    # --- stuck meter: same non-zero value as the previous hour
    prev = m.groupby(keys)["load_mw"].shift(1)
    m["is_stuck"] = (m["load_mw"] > 0) & (m["load_mw"] == prev)
    r["stuck_hours"] = int(m["is_stuck"].sum())

    # --- impossible values after the kW fix
    m["is_outlier"] = m["load_mw"] > CAP_MULT * m["capacity_mw"]
    r["outlier_hours"] = int(m["is_outlier"].sum())

    # --- rearranged feeders: old level is not today's demand
    m["is_rearranged"] = False
    for f, d in REARRANGED.items():
        old = (m["feeder_id"] == f) & (m["ts"] < pd.Timestamp(d))
        if "window_id" in m.columns:   # only matters if the window's target day is after the split
            after = m.groupby("window_id")["ts"].transform("max") >= pd.Timestamp(d) - pd.Timedelta(days=1)
            old &= after
        m.loc[old, "is_rearranged"] = True
    r["rearranged_hours"] = int(m["is_rearranged"].sum())

    # --- status (first reason wins) and clean columns
    flags = {"missing": "is_missing", "off": "is_off", "partial": "is_partial", "pickup": "is_pickup",
             "stuck": "is_stuck", "outlier": "is_outlier", "rearranged": "is_rearranged"}
    m["status"] = "ok"
    for s in reversed(STATUS_ORDER):
        m.loc[m[flags[s]], "status"] = s
    # load_clean: a trustworthy reading of real demand (used for history features)
    bad_reading = m[["is_missing", "is_off", "is_partial", "is_pickup", "is_stuck", "is_outlier"]].any(axis=1)
    m["load_clean"] = m["load_mw"].where(~bad_reading)
    # demand: the training target for Task B (also excludes the old F12 level)
    m["demand"] = m["load_clean"].where(~m["is_rearranged"])
    r["status_counts"] = m["status"].value_counts().to_dict()
    r["target_hours"] = int(m["demand"].notna().sum())

    m["date"] = m["ts"].dt.normalize()
    m["hour"] = m["ts"].dt.hour
    cols = keys + ["grid_station", "ts", "date", "hour", "load", "voltage_kv", "load_mw", "kw_fixed",
                   "shed_min", "trip_min", "off_min", "k_before", "is_missing", "is_off", "is_partial",
                   "is_pickup", "is_stuck", "is_outlier", "is_rearranged", "status", "load_clean", "demand"]
    rep["meter"] = r
    return m[cols]


def fill_history(m: pd.DataFrame, past_only: bool) -> pd.DataFrame:
    """Fill gaps in load_clean for use as history features. Never fills with 0.

    1. Gaps of up to 2 hours: straight line between neighbours (past_only: carry last value).
    2. Longer gaps: median of the same hour on other days
       (past_only: previous 7 days only, so training rows never see the future).
    3. Hours never seen on any day (e.g. shed at 21:00 every day): interpolate the
       day profile from the neighbouring hours.
    4. Anything left stays empty (LightGBM handles it).
    """
    keys = _keys(m)
    m = m.sort_values(keys + ["ts"]).copy()
    out = []
    for _, d in m.groupby(keys, sort=False):
        s = d["load_clean"]
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        gap_len = isna.groupby(run_id).transform("sum").where(isna, 0)
        short = isna & (gap_len <= SHORT_GAP)
        if past_only:
            f1 = s.ffill(limit=SHORT_GAP)
        else:
            f1 = s.interpolate(limit_area="inside")
        filled = s.where(~short, f1)
        method = pd.Series(np.where(s.notna(), "real", np.where(short & filled.notna(), "short_gap", "")),
                           index=s.index)
        hour = d["hour"]
        piv = pd.DataFrame({"date": d["date"], "hour": hour, "v": s}).pivot_table(
            index="date", columns="hour", values="v", dropna=False).reindex(columns=range(24))
        if past_only:
            med = piv.rolling(7, min_periods=1).median().shift(1)   # previous 7 days only
        else:
            med = pd.DataFrame([piv.median()] * len(piv), index=piv.index)
        # day profile with unseen hours interpolated from neighbouring hours (wraps around midnight)
        wrap = pd.concat([med, med, med], axis=1)
        wrap.columns = range(72)
        prof = wrap.interpolate(axis=1, limit_area="inside").iloc[:, 24:48]
        prof.columns = range(24)
        lk = lambda t: t.stack(future_stack=True).rename("v").reset_index().rename(columns={"level_1": "hour"})
        dh = d[["date", "hour"]]
        sh = dh.merge(lk(med), on=["date", "hour"], how="left")["v"].values
        pr = dh.merge(lk(prof), on=["date", "hour"], how="left")["v"].values
        need = filled.isna()
        filled = filled.where(~need, pd.Series(sh, index=s.index))
        method = method.where(~(need & filled.notna()), "same_hour_median")
        need = filled.isna()
        filled = filled.where(~need, pd.Series(pr, index=s.index))
        method = method.where(~(need & filled.notna()), "profile_interp")
        method = method.where(filled.notna(), "empty")
        out.append(d.assign(load_filled=filled, fill_method=method))
    return pd.concat(out)


# ----------------------------------------------------------------------------- weather, tasks
def clean_weather(w: pd.DataFrame, rep: dict) -> pd.DataFrame:
    w = w.copy()
    keys = ["window_id"] if "window_id" in w.columns else []
    n0 = len(w)
    w["ts"] = pd.to_datetime(w["ts_local"])
    w = w.drop_duplicates(keys + ["ts"])
    w["is_forecast"] = (w["source"] == "forecast").astype(int)
    num = ["temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct"]
    parts = []
    for _, d in (w.groupby(keys) if keys else [(None, w)]):
        idx = pd.date_range(d["ts"].min(), d["ts"].max(), freq="h")
        d = d.set_index("ts").reindex(idx).rename_axis("ts").reset_index()
        for k in keys:
            d[k] = d[k].ffill().bfill()
        d[num] = d[num].interpolate(limit_direction="both")
        d["is_forecast"] = d["is_forecast"].ffill()
        parts.append(d)
    w = pd.concat(parts, ignore_index=True)
    rep["weather"] = dict(rows=n0, duplicates=int(n0 - len(w.dropna(subset=['source']))),
                          hours_filled=int(w["source"].isna().sum()),
                          forecast_hours=int(w["is_forecast"].sum()))
    w["date"] = w["ts"].dt.normalize()
    w["hour"] = w["ts"].dt.hour
    return w[keys + ["ts", "date", "hour"] + num + ["is_forecast"]]


def clean_task_a_train(l: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """complaints_24h in train counts the 24h ending at the END of each block, so it includes the
    block's own trip (leak). The test value is a snapshot at 00:00 on the target day = the 24h before
    the day starts = previous day's block 3 value in train. complaints_prev rebuilds that."""
    l = l.copy()
    l["date"] = pd.to_datetime(l["date"])
    b3 = l[l["block"] == 3][["feeder_id", "date", "complaints_24h"]].copy()
    b3["date"] = b3["date"] + pd.Timedelta(days=1)
    l = l.rename(columns={"complaints_24h": "complaints_24h_leaky"})
    l = l.merge(b3.rename(columns={"complaints_24h": "complaints_prev"}), on=["feeder_id", "date"], how="left")
    rep["task_a_train"] = dict(rows=len(l), positives=int(l["trip"].sum()),
                               trip_rate=round(float(l["trip"].mean()), 4),
                               complaints_prev_missing=int(l["complaints_prev"].isna().sum()))
    return l


# ----------------------------------------------------------------------------- folder runner
def clean_folder(split_dir: Path, feeders: pd.DataFrame, out_dir: Path | None = None) -> dict:
    """Clean one folder (train layout or test layout). Returns dict of DataFrames."""
    split_dir = Path(split_dir)
    rep: dict = {"folder": str(split_dir)}
    shed = clean_shedding(pd.read_csv(split_dir / "shedding_log.csv"), rep)
    trips = clean_trips(pd.read_csv(split_dir / "trip_log.csv"), rep)
    meter = clean_meter(pd.read_csv(split_dir / "meter_readings.csv"), feeders, shed, trips, rep)
    weather = clean_weather(pd.read_csv(split_dir / "weather.csv"), rep)
    res = {"meter": meter, "shedding": shed, "trips": trips, "weather": weather}

    if (split_dir / "task_a_labels.csv").exists():
        res["task_a"] = clean_task_a_train(pd.read_csv(split_dir / "task_a_labels.csv"), rep)
    if (split_dir / "task_a_rows.csv").exists():
        a = pd.read_csv(split_dir / "task_a_rows.csv", parse_dates=["date"])
        res["task_a"] = a.rename(columns={"complaints_24h": "complaints_prev"})
    if (split_dir / "task_b_rows.csv").exists():
        res["task_b"] = pd.read_csv(split_dir / "task_b_rows.csv", parse_dates=["date"])
    if (split_dir / "station_supply.csv").exists():
        res["station_supply"] = pd.read_csv(split_dir / "station_supply.csv", parse_dates=["date"])

    if "window_id" in meter.columns:   # test: each window is self-contained history
        res["meter"] = fill_history(meter, past_only=False)
    else:                              # train: fill using the past only
        res["meter"] = fill_history(meter, past_only=True)
    rep["fill_methods"] = res["meter"]["fill_method"].value_counts().to_dict()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, df in res.items():
            df.to_parquet(out_dir / f"{name}.parquet", index=False)
        (out_dir / "cleaning_report.json").write_text(json.dumps(rep, indent=2, default=str))
    res["report"] = rep
    return res


def main():
    feeders, cal = load_static(RAW)
    OUT.mkdir(parents=True, exist_ok=True)
    feeders.to_parquet(OUT / "feeders.parquet", index=False)
    cal.to_parquet(OUT / "calendar.parquet", index=False)
    for split in ["train", "test"]:
        res = clean_folder(RAW / split, feeders, OUT / split)
        print(f"\n===== {split}")
        print(json.dumps(res["report"], indent=2, default=str))


if __name__ == "__main__":
    main()
