"""Cut a test-style folder (with hidden answers) out of the raw training data.

Layout made (same as dataset/raw/test):
  backtest/<name>/feeders.csv, calendar.csv
  backtest/<name>/test/    meter_readings, shedding_log, trip_log, weather, task_a_rows,
                           task_b_rows, station_supply, sample_submission_a/b/c
  backtest/<name>/answers/ answer_a.csv (row_id, trip), answer_b.csv (row_id, demand, measured)

- History files are raw rows (UTC meter times, kW periods, duplicates, DD/MM/YYYY dates), so the
  whole pipeline including cleaning is tested.
- Target-day weather is the observed weather with small noise, marked source=forecast.
- complaints_24h = previous day's block 3 value (same meaning as the test 00:00 snapshot).
- Supply: true station demand x a supply/demand ratio profile taken from the real test supply.
- True demand per hour: measured where trusted, rebuilt otherwise (see tune_c.truth_table).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "raw"
PROC = ROOT / "dataset" / "processed"
BT = ROOT / "backtest"

_cache: dict = {}


def _raw():
    if not _cache:
        _cache["meter"] = pd.read_csv(RAW / "train" / "meter_readings.csv")
        _cache["meter"]["_ts"] = pd.to_datetime(_cache["meter"]["ts"])
        s = pd.read_csv(RAW / "train" / "shedding_log.csv")
        s["_d"] = pd.to_datetime(s["date"], format="%d/%m/%Y")
        _cache["shed"] = s
        t = pd.read_csv(RAW / "train" / "trip_log.csv")
        t["_t"] = pd.to_datetime(t["trip_time"])
        _cache["trip"] = t
        w = pd.read_csv(RAW / "train" / "weather.csv")
        w["_t"] = pd.to_datetime(w["ts_local"])
        _cache["weather"] = w
        lab = pd.read_csv(RAW / "train" / "task_a_labels.csv", parse_dates=["date"])
        _cache["labels"] = lab
        _cache["feeders"] = pd.read_csv(RAW / "feeders.csv", parse_dates=["commissioned"])
        from tune_c import truth_table
        tr = truth_table(_cache["feeders"])
        m = pd.read_parquet(PROC / "train" / "meter.parquet", columns=["feeder_id", "date", "hour", "status"])
        _cache["truth"] = tr.merge(m, on=["feeder_id", "date", "hour"], how="left")
        st = pd.read_parquet(PROC / "test" / "station_supply.parquet")
        _cache["supply_test"] = st
    return _cache


def supply_ratios():
    """avail / forecast station demand on the real test (our current forecast), per station profile."""
    if "ratios" in _cache:
        return _cache["ratios"]
    from features import SUB4, features_b, test_panel
    from predict import load_b, predict_b
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")
    res = {k: pd.read_parquet(PROC / "test" / f"{k}.parquet") for k in ["meter", "weather", "trips", "task_a", "task_b"]}
    fb = features_b(test_panel(res, feeders), feeders, cal)
    fb["pred"] = predict_b(fb, load_b(SUB4))
    st = fb.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id").groupby(
        ["window_id", "grid_station", "hour"])["pred"].sum().reset_index()
    st = st.merge(_raw()["supply_test"], on=["window_id", "grid_station", "hour"])
    st["r"] = st["available_mw"] / st["pred"]
    _cache["ratios"] = {gs: [g.sort_values("hour")["r"].values for _, g in d.groupby("window_id")]
                        for gs, d in st.groupby("grid_station")}
    return _cache["ratios"]


def make_case(name: str, target_days, seed: int = 0, weather_noise: bool = True) -> Path:
    R = _raw()
    rng = np.random.default_rng(seed)
    root = BT / name
    test, ans = root / "test", root / "answers"
    if root.exists():
        shutil.rmtree(root)
    test.mkdir(parents=True)
    ans.mkdir(parents=True)
    shutil.copy(RAW / "feeders.csv", root / "feeders.csv")
    shutil.copy(RAW / "calendar.csv", root / "calendar.csv")
    feeders = R["feeders"]
    fl = feeders["feeder_id"].tolist()
    ratios = supply_ratios()

    meters, sheds, trips, weathers, rows_a, rows_b, supplies, ans_a, ans_b = ([] for _ in range(9))
    for wid, td in enumerate(pd.to_datetime(sorted(target_days))):
        h0, h1 = td - pd.Timedelta(days=7), td                                  # history [h0, h1) in PKT
        m = R["meter"]
        mm = m[(m["_ts"] >= h0 - pd.Timedelta(hours=5)) & (m["_ts"] < h1 - pd.Timedelta(hours=5))]
        meters.append(mm.drop(columns="_ts").assign(window_id=wid))
        s = R["shed"]
        sheds.append(s[(s["_d"] >= h0) & (s["_d"] < h1)].drop(columns="_d").assign(window_id=wid))
        t = R["trip"]
        trips.append(t[(t["_t"] >= h0) & (t["_t"] < h1)].drop(columns="_t").assign(window_id=wid))
        w = R["weather"]
        wh = w[(w["_t"] >= h0) & (w["_t"] < h1)].drop(columns="_t").copy()
        wt = w[(w["_t"] >= td) & (w["_t"] < td + pd.Timedelta(days=1))].drop(columns="_t").copy()
        if weather_noise:   # a forecast is not perfect
            n = len(wt)
            wt["temp_c"] = (wt["temp_c"] + rng.normal(0, 1.0, n)).round(1)
            wt["humidity"] = (wt["humidity"] + rng.normal(0, 4.0, n)).clip(5, 100).round(1)
            wt["wind_kmh"] = (wt["wind_kmh"] * rng.normal(1, 0.1, n)).clip(0).round(1)
        wt["source"] = "forecast"
        weathers.append(pd.concat([wh, wt]).assign(window_id=wid))

        lab = R["labels"]
        prev = lab[(lab["date"] == td - pd.Timedelta(days=1)) & (lab["block"] == 3)].set_index("feeder_id")["complaints_24h"]
        today = lab[lab["date"] == td].set_index(["feeder_id", "block"])["trip"]
        for b in range(4):
            for f in fl:
                rows_a.append(dict(window_id=wid, feeder_id=f, date=td.strftime("%Y-%m-%d"), block=b,
                                   complaints_24h=int(prev.get(f, 0))))
                exists = td >= feeders.set_index("feeder_id").loc[f, "commissioned"]
                ans_a.append(today.get((f, b), np.nan) if exists else np.nan)

        tr = R["truth"]
        tt = tr[tr["date"] == td].set_index(["feeder_id", "hour"])
        for f in fl:
            exists = td >= feeders.set_index("feeder_id").loc[f, "commissioned"]
            for h in range(24):
                rows_b.append(dict(window_id=wid, feeder_id=f, date=td.strftime("%Y-%m-%d"), hour=h))
                if exists and (f, h) in tt.index:
                    v = tt.loc[(f, h)]
                    ans_b.append((v["truth"], v["status"] in ("ok", "rearranged")))
                else:
                    ans_b.append((0.0 if not exists else np.nan, False))
        dem = pd.DataFrame(rows_b[-len(fl) * 24:]).assign(demand=[a for a, _ in ans_b[-len(fl) * 24:]])
        dem = dem.merge(feeders[["feeder_id", "grid_station"]], on="feeder_id")
        st = dem.groupby(["grid_station", "hour"])["demand"].sum().reset_index()
        for gs, g in st.groupby("grid_station"):
            prof = ratios[gs][rng.integers(len(ratios[gs]))]
            for h, v in zip(g["hour"], g["demand"]):
                supplies.append(dict(window_id=wid, grid_station=gs, date=td.strftime("%Y-%m-%d"), hour=h,
                                     available_mw=round(float(v * prof[h]), 2)))

    cols_m = ["window_id", "feeder_id", "ts", "load", "voltage_kv"]
    pd.concat(meters)[cols_m].sample(frac=1, random_state=seed).to_csv(test / "meter_readings.csv", index=False)
    pd.concat(sheds)[["window_id", "feeder_id", "date", "start_time", "end_time", "type"]].to_csv(test / "shedding_log.csv", index=False)
    pd.concat(trips)[["window_id", "feeder_id", "trip_time", "restored_time", "cause"]].to_csv(test / "trip_log.csv", index=False)
    pd.concat(weathers)[["window_id", "ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct", "source"]].to_csv(
        test / "weather.csv", index=False)
    a = pd.DataFrame(rows_a)
    a.insert(0, "row_id", range(len(a)))
    a.to_csv(test / "task_a_rows.csv", index=False)
    b = pd.DataFrame(rows_b).sort_values(["window_id", "feeder_id", "hour"]).reset_index(drop=True)
    order = pd.DataFrame(rows_b).reset_index().sort_values(["window_id", "feeder_id", "hour"])["index"].values
    b.insert(0, "row_id", range(len(b)))
    b.to_csv(test / "task_b_rows.csv", index=False)
    pd.DataFrame(supplies).to_csv(test / "station_supply.csv", index=False)
    pd.DataFrame({"row_id": a["row_id"], "trip_prob": 0.05, "trip_flag": 0}).to_csv(test / "sample_submission_a.csv", index=False)
    pd.DataFrame({"row_id": b["row_id"], "demand_mw": 3.0}).to_csv(test / "sample_submission_b.csv", index=False)
    pd.DataFrame({"row_id": b["row_id"], "shed": 0}).to_csv(test / "sample_submission_c.csv", index=False)
    pd.DataFrame({"row_id": a["row_id"], "trip": ans_a}).to_csv(ans / "answer_a.csv", index=False)
    ab = [ans_b[i] for i in order]
    pd.DataFrame({"row_id": b["row_id"], "demand": [x for x, _ in ab], "measured": [int(y) for _, y in ab]}).to_csv(
        ans / "answer_b.csv", index=False)
    return root
