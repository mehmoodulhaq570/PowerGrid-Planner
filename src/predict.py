"""Full pipeline: test-style folder -> submission_a/b/c.csv (+ a plan cost estimate).

Used by the app (frontend/app.py) and from the command line:
    python src/predict.py <test_folder> [<out_folder>] [<models_folder>]
No retraining: it only loads the saved models in models/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import clean_folder  # noqa: E402
from features import features_a, features_b, test_panel  # noqa: E402
from planner import plan_all  # noqa: E402
from replay import replay_all  # noqa: E402
from train_a import block_pred_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REQUIRED = {
    "meter_readings.csv": ["window_id", "feeder_id", "ts", "load", "voltage_kv"],
    "shedding_log.csv": ["window_id", "feeder_id", "date", "start_time", "end_time"],
    "trip_log.csv": ["window_id", "feeder_id", "trip_time", "restored_time"],
    "weather.csv": ["window_id", "ts_local", "temp_c", "humidity", "wind_kmh", "rain_mm", "cloud_pct", "source"],
    "task_a_rows.csv": ["row_id", "window_id", "feeder_id", "date", "block", "complaints_24h"],
    "task_b_rows.csv": ["row_id", "window_id", "feeder_id", "date", "hour"],
    "station_supply.csv": ["window_id", "grid_station", "date", "hour", "available_mw"],
}


def find_static(folder: Path, name: str) -> Path:
    """feeders.csv / calendar.csv: in the folder, its parent, or the copy kept with the models."""
    for p in [folder / name, folder.parent / name, MODELS / name]:
        if p.exists():
            return p
    raise FileNotFoundError(f"{name} not found next to {folder} or in models/")


def check_folder(folder: Path) -> list[str]:
    problems = []
    for f, cols in REQUIRED.items():
        p = folder / f
        if not p.exists():
            problems.append(f"missing file: {f}")
            continue
        have = set(pd.read_csv(p, nrows=1).columns)
        miss = [c for c in cols if c not in have]
        if miss:
            problems.append(f"{f}: missing columns {miss}")
    if not problems:
        b = pd.read_csv(folder / "task_b_rows.csv", usecols=["window_id", "feeder_id", "hour"])
        n = b.groupby(["window_id", "feeder_id"])["hour"].agg(["size", "nunique"])
        bad = n[(n["size"] != 24) | (n["nunique"] != 24)]
        if len(bad):
            w, f = bad.index[0]
            problems.append(f"task_b_rows.csv: every feeder needs hours 0 to 23 once per window; "
                            f"{len(bad)} do not (first: window {w}, {f})")
    return problems


def supply_warnings(det: pd.DataFrame) -> list[str]:
    """Hours with no supply value: the planner cannot see a shortage there, so it sheds nothing."""
    m = det.loc[det["available_mw"].isna(), ["window_id", "grid_station", "hour"]].drop_duplicates()
    return [f"{gs}, window {w}: no available_mw for {len(g)} hours ({g['hour'].min()} to {g['hour'].max()}). "
            f"Nothing is shed in those hours."
            for (w, gs), g in m.groupby(["window_id", "grid_station"])]


def load_b(md=None):
    md = Path(md) if md else MODELS
    if (md / "normal_model.npz").exists():               # formula model (experiments/b_boost), numpy only
        return dict(b=None, b_dir=md, b_meta=json.loads((md / "task_b_meta.json").read_text()),
                    profile=pd.read_parquet(md / "feeder_profile.parquet"))
    meta = json.loads((md / "task_b_meta.json").read_text())
    members = meta.get("members") or [dict(name="raw", target=meta.get("target", "raw"), file="task_b.txt")]
    prof = pd.read_parquet(md / "feeder_profile.parquet") if (md / "feeder_profile.parquet").exists() else None
    return dict(b=[(m["target"], lgb.Booster(model_file=str(md / m["file"]))) for m in members], b_meta=meta,
                profile=prof)


def load_a(md=None):
    md = Path(md) if md else MODELS
    if (md / "task_a_hazard.json").exists():             # compact hazard model (experiments/a_next)
        return dict(a=None, a_meta=json.loads((md / "task_a_meta.json").read_text()),
                    a_hazard=json.loads((md / "task_a_hazard.json").read_text()))
    meta = json.loads((md / "task_a_meta.json").read_text())
    hourly = meta.get("hourly")
    files = [] if hourly else meta.get("files") or ["task_a.txt"]      # block models only if there is no hourly one
    ah = [(x["target"], lgb.Booster(model_file=str(md / x["file"]))) for x in hourly["files"]] if hourly else None
    return dict(a=[lgb.Booster(model_file=str(md / f)) for f in files], a_meta=meta, a_hourly=ah,
                rates=pd.read_parquet(md / "task_a_rates.parquet"))


def load_models(md=None):
    md = Path(md) if md else MODELS
    need = ["task_b_meta.json", "task_a_meta.json", "task_c.json"]
    miss = [n for n in need if not (md / n).exists()]
    if miss:
        raise FileNotFoundError(f"Models not found ({miss}). Run src/train_b.py, src/train_a.py, src/tune_c.py.")
    c = json.loads((md / "task_c.json").read_text())
    pool = None
    if c.get("planner") == "risk":                       # risk-aware planner needs the error pool
        from planner_risk import ResidPool
        pool = ResidPool(pd.read_parquet(md / "task_c_resid.parquet"))
    if c.get("planner") == "next":                       # whole-day search on all past error days
        from planner_next import ErrorPool
        pool = ErrorPool(pd.read_parquet(md / "task_c_resid.parquet"))
    return dict(**load_b(md), **load_a(md), c=c, c_pool=pool)


def predict_b(fb, M):
    """Average of the Task B members (raw MW and/or relative-to-level targets).
    Rows with no usable history (level7 empty, e.g. a meter dead all week) get the raw member only,
    or, if that is empty too, the feeder's typical demand for that month and hour from training."""
    X = fb.assign(feeder_idx=fb["feeder_id"].str[1:].astype(int))[M["b_meta"]["features"]]
    ps = []
    for kind, m in M["b"]:
        p = m.predict(X)
        ps.append(p * fb["level7"].values if kind == "relative" else p)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = np.nanmean(np.vstack(ps), axis=0)
    no_hist = fb["level7"].isna().values
    prof = M.get("profile")
    if prof is not None and no_hist.any():
        typ = typical_demand(fb, prof)
        pred = np.where(no_hist & np.isfinite(typ), typ, pred)
    return np.clip(np.nan_to_num(pred, nan=0.0), 0, None)


def typical_demand(fb, prof):
    """The feeder's usual demand for the month and hour, from training."""
    key = fb[["feeder_id", "hour"]].assign(month=pd.to_datetime(fb["date"]).dt.month)
    return key.merge(prof, on=["feeder_id", "month", "hour"], how="left")["typical"].values


def predict_b_folder(res, fb, feeders, cal, M):
    """Task B forecast for a cleaned folder, in the row order of fb, with the model kind found in the models folder."""
    if not M.get("b_dir"):
        return predict_b(fb, M)
    from predict_b2 import predict_b2
    key = ["window_id", "feeder_id", "date", "hour"]
    p = fb[key].merge(predict_b2(res, feeders, cal, M["b_dir"]), on=key, how="left")["demand_mw"].values
    return np.where(np.isfinite(p), p, np.nan_to_num(typical_demand(fb, M["profile"])))     # e.g. no weather given


def predict_a_folder(res, fa, fb, pred_b, M):
    if not M.get("a_hazard"):
        return predict_a(fa, fb, pred_b, M)
    import hazard
    from train_a_hourly import hourly_frame
    p = hazard.predict(hourly_frame(fb, fa, np.asarray(pred_b)), res["trips"], M["a_hazard"])
    a = fa.merge(p.rename(columns={"p_haz": "trip_prob"}), on=["window_id", "date", "feeder_id", "block"], how="left")
    return a, a["trip_prob"].fillna(a["trip_prob"].mean()).values


def predict_a(fa, fb, pred_b, M):
    day = ["window_id", "date", "feeder_id"]
    a = fa.merge(block_pred_features(fb, pred_b, day), on=day + ["block"], how="left")
    a = a.merge(M["rates"], on=["feeder_id", "block"], how="left")
    prior = M["a_meta"]["prior"]
    a = a.fillna({"rate_f": prior, "rate_fb": prior})
    if M.get("a_hourly"):                                   # hour-level model, combined per block
        from train_a_hourly import hourly_frame, to_block
        hm = M["a_meta"]["hourly"]
        h = hourly_frame(fb, a, np.asarray(pred_b)).merge(M["rates"], on=["feeder_id", "block"], how="left")
        h = h.fillna({"rate_f": prior, "rate_fb": prior})
        q = np.ones(len(h))
        for tgt in hm["targets"]:
            q *= 1 - np.mean([m.predict(h[hm["features"]]) for t, m in M["a_hourly"] if t == tgt], axis=0)
        blk = to_block(h, 1 - q)
        keys = [k for k in ["window_id", "date", "feeder_id", "block"] if k in blk.columns]
        a = a.merge(blk, on=keys, how="left")
        return a, a["trip_prob"].fillna(prior).values
    X = a[M["a_meta"]["features"]]
    return a, np.mean([m.predict(X) for m in M["a"]], axis=0)


def run(folder, out_dir=None, log=print, models_dir=None):
    """Returns dict of DataFrames: sub_a, sub_b, sub_c, detail (feeder x hour), risk (feeder x block),
    station (station x hour), cost (station-day plan cost if the forecast is exact), info, and
    outlook_hours / outlook_days (overload chance and mean cost on past forecast errors; None without
    the error pool)."""
    t0 = time.time()
    folder = Path(folder)
    problems = check_folder(folder)
    if problems:
        raise ValueError("Folder problems: " + "; ".join(problems))
    M = load_models(models_dir)
    feeders = pd.read_csv(find_static(folder, "feeders.csv"), parse_dates=["commissioned"])
    cal = pd.read_csv(find_static(folder, "calendar.csv"), parse_dates=["date"])

    log("1/5 cleaning data")
    res = clean_folder(folder, feeders)
    log("2/5 building features")
    p = test_panel(res, feeders)
    fb = features_b(p, feeders, cal)
    fa = features_a(p, fb)
    log("3/5 demand forecast (Task B)")
    fb["demand_mw"] = predict_b_folder(res, fb, feeders, cal, M)
    log("4/5 trip risk (Task A)")
    a, prob = predict_a_folder(res, fa, fb, fb["demand_mw"].values, M)
    th = M["a_meta"]["threshold"]
    a["trip_prob"], a["trip_flag"] = prob, (prob >= th).astype(int)

    log("5/5 shedding plan (Task C)")
    rows_b, rows_a, supply = res["task_b"], res["task_a"], res["station_supply"]
    det = rows_b.merge(fb[["window_id", "feeder_id", "date", "hour", "demand_mw"]],
                       on=["window_id", "feeder_id", "date", "hour"], how="left")
    det = det.merge(feeders[["feeder_id", "grid_station", "category", "critical", "priority_weight", "capacity_mw"]],
                    on="feeder_id", how="left")
    det = det.merge(supply, on=["window_id", "grid_station", "date", "hour"], how="left")
    det["demand_mw"] = det["demand_mw"].fillna(0)
    margin, spread = M["c"].get("margin", 0.0), M["c"].get("spread", 0.0)
    if M["c"].get("planner") == "next":
        from planner_next import plan_all_risk
        det = plan_all_risk(det, M["c_pool"], scale=M["c"]["resid_scale"])
    elif M.get("c_pool") is not None:
        from planner_risk import plan_all_risk
        det = plan_all_risk(det, M["c_pool"], S=M["c"].get("scenarios", 40), seed=M["c"].get("seed", 0),
                            local_search=M["c"].get("local_search", False),
                            scale=M["c"].get("resid_scale", 1.0))
    else:
        det = plan_all(det, margin=margin, spread=spread)
    det = det.sort_values("row_id").reset_index(drop=True)

    # plan cost if the forecast were exactly right (the real cost needs real demand)
    _, cost = replay_all(det.assign(demand_true=det["demand_mw"]))
    risk = rows_a.merge(a[["window_id", "feeder_id", "date", "block", "trip_prob", "trip_flag"]],
                        on=["window_id", "feeder_id", "date", "block"], how="left").sort_values("row_id")
    station = det.groupby(["window_id", "date", "grid_station", "hour"]).agg(
        forecast_mw=("demand_mw", "sum"), available_mw=("available_mw", "first"),
        served_mw=("demand_mw", lambda s: s[det.loc[s.index, "shed"] == 0].sum()),
        feeders_shed=("shed", "sum")).reset_index()

    hours = days = None
    if M.get("c_pool") is not None:
        from planner_risk import plan_outlook
        hours, days = plan_outlook(det, M["c_pool"], scale=M["c"].get("outlook_scale", 1.0))

    out = dict(
        sub_a=risk[["row_id", "trip_prob", "trip_flag"]].reset_index(drop=True),
        sub_b=det[["row_id", "demand_mw"]],
        sub_c=det[["row_id", "shed"]],
        detail=det, risk=risk, station=station, cost=cost, outlook_hours=hours, outlook_days=days,
        info=dict(windows=int(det["window_id"].nunique()), rows_a=len(risk), rows_b=len(det),
                  threshold=th, margin=margin, flagged=int(risk["trip_flag"].sum()),
                  warnings=supply_warnings(det), shed_hours=int(det["shed"].sum()), est_cost=float(cost["total"].sum()),
                  seconds=round(time.time() - t0, 1)),
    )
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out["sub_a"].to_csv(out_dir / "submission_a.csv", index=False)
        out["sub_b"].to_csv(out_dir / "submission_b.csv", index=False)
        out["sub_c"].to_csv(out_dir / "submission_c.csv", index=False)
    log(f"done in {out['info']['seconds']} s")
    return out


def main():
    if len(sys.argv) < 2:
        print("usage: python src/predict.py <test_folder> [<out_folder>] [<models_folder>]")
        sys.exit(1)
    folder = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs"
    r = run(folder, out_dir, models_dir=sys.argv[3] if len(sys.argv) > 3 else None)
    i = r["info"]
    print("\n===== report")
    print(f"windows {i['windows']}, Task A rows {i['rows_a']}, Task B/C rows {i['rows_b']}")
    print(f"Task A: cut-off {i['threshold']:.3f}, flagged blocks {i['flagged']} of {i['rows_a']}")
    print(f"Task B: mean forecast {r['sub_b']['demand_mw'].mean():.2f} MW")
    print(f"Task C: shed feeder-hours {i['shed_hours']}, cost if the forecast is exact {i['est_cost']:.0f}")
    if r["outlook_days"] is not None:
        o = r["outlook_days"]
        print(f"        with typical forecast errors: cost {o['cost_mean'].sum():.0f}, "
              f"about {o['overload_hours'].sum():.0f} overload hours of {len(o) * 24}")
    for w in i["warnings"]:
        print("WARNING", w)
    print(f"wrote 3 CSVs to {out_dir}  ({i['seconds']} s)")


if __name__ == "__main__":
    main()
