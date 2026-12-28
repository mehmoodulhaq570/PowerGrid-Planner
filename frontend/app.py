"""FEEDER-24 control room (Streamlit).

Run (from the project root):  python -m streamlit run frontend/app.py
Pick any test-style folder and press Run. Only saved models are used (src/predict.py); nothing is retrained.
FEEDER24_MODELS=<folder> runs another set of saved models (same files as models/).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))
import predict  # noqa: E402
import ui  # noqa: E402

MODEL_SETS = {"Version 5": ROOT / "models", "Submission #4": ROOT / "submissions" / "sub4" / "models"}
if os.environ.get("FEEDER24_MODELS"):
    MODEL_SETS = {"Custom": Path(os.environ["FEEDER24_MODELS"]), **MODEL_SETS}
MODEL_SETS = {k: v for k, v in MODEL_SETS.items() if (v / "task_c.json").exists()}
BLOCKS = ["00 to 06", "06 to 12", "12 to 18", "18 to 24"]
FOLDS = {"A_JulOct2025": "Jul to Oct 2025", "B_MayJun2026": "May to Jun 2026"}
# Baseline from src/check_features.py (trips in the last 7 days); the RMSE baseline is in task_b_meta.json.
BASE_AUC = {"A_JulOct2025": 0.685, "B_MayJun2026": 0.700}
ALARM = 0.15          # mark an hour when the chance of overload reaches this
PICKUP = 0.12
FEATURE_NAMES = {     # plain names for the feature charts
    "mean7": "7-day mean, same hour", "lag7": "Same hour last week", "max7": "7-day max, same hour",
    "med7": "7-day median, same hour", "dow": "Weekday", "lag7_rel": "Last week vs feeder level",
    "feeder_idx": "Feeder", "holiday": "Holiday", "level7": "Feeder level, 7 days", "lag1": "Same hour yesterday",
    "rate_fb": "Long-run trip rate, feeder and block", "rate_f": "Long-run trip rate, feeder",
    "pred_cap_h": "Forecast load vs capacity", "blocks_since_trip": "Time since last trip", "hour": "Hour",
    "w_temp_c": "Temperature", "w_wind_kmh": "Wind", "w_tmax": "Day's highest temperature", "trips1": "Trips yesterday",
    "trips7": "Trips, last 7 days", "trips3": "Trips, last 3 days", "pred_oof": "Forecast load", "w_rain_mm": "Rain",
    "peak_rel": "Peak vs level", "pred_rel_h": "Forecast load vs level", "pred_peak_frac": "Load vs day's peak",
    "volt7": "Voltage, 7 days", "volt7_min": "Lowest voltage", "level_cap": "Level vs capacity", "age": "Transformer age",
}

st.set_page_config(page_title="FEEDER-24 control room", page_icon="⚡", layout="wide",
                   initial_sidebar_state="collapsed")
ss = st.session_state


def show(html_text):
    st.markdown(html_text, unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def model_info(folder: str):
    """Validation numbers, the files the app really loads, and feature shares of the model in use."""
    import lightgbm as lgb
    md = Path(folder)
    a, b, c = (json.loads((md / f).read_text()) for f in ["task_a_meta.json", "task_b_meta.json", "task_c.json"])
    formula, hazard = b.get("kind") == "formula", a.get("kind") == "hazard"
    fa = (["task_a_hazard.json"] if hazard else [x["file"] for x in a["hourly"]["files"]] if a.get("hourly")
          else a.get("files", ["task_a.txt"]))
    fb = ["normal_model.npz", "correction.npz", "meta.json"] if formula else [m["file"] for m in b.get("members", [dict(file="task_b.txt")])]
    data = ["feeder_profile.parquet", "task_a_rates.parquet"] + (["task_c_resid.parquet"] if c.get("planner") in ("risk", "next") else [])
    size = sum((md / f).stat().st_size for f in fa + fb + data if (md / f).exists()) / 1e6
    if hazard:                                  # how many times more likely a trip becomes
        k = json.loads((md / fa[0]).read_text())["coef"]
        load = sum(v * 5 * (1 - float(n[5:])) for n, v in k.items() if n.startswith("load_"))
        times = {"Load at 100% of capacity instead of 65%": load, "Wind above 35 km/h": k["storm"],
                 "Heavy rain, 8 mm in the hour": k["rain"], "Heat above 42 °C": k["heat"], "Trip in the last 48 hours": k["excited"]}
        top = sorted(((n, float(np.exp(v))) for n, v in times.items()), key=lambda t: -t[1])
        return dict(a=a, b=b, c=c, size=size, hazard=top)
    gain = 0
    for f in fa:
        m = lgb.Booster(model_file=str(md / f))
        gain = gain + pd.Series(m.feature_importance("gain"), index=m.feature_name())
    top_a = (gain / gain.sum()).sort_values(ascending=False).head(8)
    return dict(a=a, b=b, c=c, size=size, top_a=list(top_a.items()))


def folder_key(folder: str):
    p = Path(folder)
    return tuple(sorted((f.name, f.stat().st_mtime) for f in p.glob("*.csv"))) if p.is_dir() else ()


@st.cache_data(show_spinner=False, max_entries=3)
def run_cached(folder: str, models: str, _key, key):
    return predict.run(folder, None, log=lambda m: None, models_dir=models)


def station_day(res, w, gs):
    """Everything the views need for one station and window."""
    det = res["detail"]
    g = det[(det.window_id == w) & (det.grid_station == gs)].sort_values(["feeder_id", "hour"])
    f = g.groupby("feeder_id", sort=True)[["category", "critical", "priority_weight", "capacity_mw"]].first()
    F = len(f)
    D = g["demand_mw"].values.reshape(F, 24)
    S = g["shed"].values.reshape(F, 24)
    A = g.groupby("hour")["available_mw"].first().reindex(range(24)).values
    k = np.zeros(F, int)
    after = np.zeros(24)
    for h in range(24):
        draw = D[:, h] * (1 + PICKUP * np.minimum(k, 3))
        after[h] = draw[S[:, h] == 0].sum()
        k = np.where(S[:, h] == 1, k + 1, 0)
    r = res["risk"]
    r = r[(r.window_id == w) & r.feeder_id.isin(f.index)]
    out = dict(gs=gs, f=f, D=D, S=S, A=A, total=D.sum(0), after=after, risk=r,
               short=np.nan_to_num(np.clip(D.sum(0) - A, 0, None)), p_over=None, lo=None, hi=None, day=None)
    if res["outlook_hours"] is not None:
        o = res["outlook_hours"]
        o = o[(o.window_id == w) & (o.grid_station == gs)].sort_values("hour")
        out.update(p_over=o.p_overload.values, lo=o.demand_lo.values, hi=o.demand_hi.values)
        d = res["outlook_days"]
        out["day"] = d[(d.window_id == w) & (d.grid_station == gs)].iloc[0]
    return out


def hot(text, on):
    return f'<b class="hot">{text}</b>' if on else text


def plural(n, one):
    return f"{n:,} {one}" + ("" if n == 1 else "s")


# ---------------------------------------------------------------- state and run
ss.setdefault("dark", False)
ss.setdefault("res", None)
ss.setdefault("error", None)
ss.setdefault("tab", "Day plan")
ss.setdefault("models", next(iter(MODEL_SETS)))          # the set picked in the form
ss.setdefault("folder", str(ROOT / "dataset" / "raw" / "test"))
P = ui.PALETTES["dark" if ss.dark else "light"]
show(ui.css(P))


def start_run():
    ss.run_now = True


def open_station(gs):
    ss.station = gs
    ss.tab = "One station"


def folder_form(where):
    """Folder path and Run button: on the start page before the first run, later in the header."""
    st.text_input("Folder with the input files", key=f"folder_{where}", value=ss.folder,
                  help="Same files as dataset/raw/test: meter readings, logs, weather, supply and the rows to predict.")
    pick = st.selectbox("Models", list(MODEL_SETS), index=list(MODEL_SETS).index(ss.models), key=f"models_{where}")
    st.button("Run the plan", type="primary", on_click=start_run, key=f"run_{where}")
    ss.folder, ss.models = ss[f"folder_{where}"], pick
    if ss.error:
        show(f'<div class="warn">{ui.esc(ss.error)}</div>')


auto = st.query_params.get("run") == "1" and ss.res is None and not ss.get("auto_done")     # ?run=1 runs on open
head = st.columns([4.6, 3, 1.5, 1.4, 1], vertical_alignment="center")
with head[0]:
    show('<div class="brand">FEEDER-24 control room</div>')
if ss.res is not None:
    with head[2], st.popover("Input folder", width="stretch"):
        folder_form("top")
with head[4]:
    st.toggle("Dark", key="dark")

if ss.pop("run_now", False) or auto:
    ss.auto_done = True
    path = Path(ss.folder)
    problems = predict.check_folder(path) if path.is_dir() else [f"There is no folder at {ss.folder}. Check the path."]
    if problems:
        ss.error = "The folder cannot be used. " + "; ".join(problems)
    else:
        try:
            with st.spinner("Cleaning the data, forecasting demand and trips, planning the day. This takes up to a minute."):
                key = folder_key(ss.folder)
                ss.res, ss.error = run_cached(ss.folder, str(MODEL_SETS[ss.models]), key, key), None
                ss.used = ss.models
        except Exception as e:  # shown to the user, the app keeps running
            ss.error = f"The run stopped: {type(e).__name__}: {e}"
    st.rerun()

res = ss.res
if res is None:
    show('<div class="start"><h1>Plan tomorrow’s load shedding for all five grid stations</h1>'
         "<p>Point to a folder with the last 7 days of data. You get the demand forecast, the feeders likely to trip, "
         "and which feeders to switch off in each hour. The saved models run as they are, nothing is retrained.</p></div>")
    with st.columns([2, 1])[0]:
        folder_form("start")
    st.stop()

det = res["detail"]
stations = sorted(det.grid_station.unique())
days = det[["window_id", "date"]].drop_duplicates().sort_values("window_id")
day_name = {r.window_id: pd.Timestamp(r.date) for r in days.itertuples()}
if ss.get("window") not in day_name:
    ss.window = next(iter(day_name))
if ss.get("station") not in stations:
    ss.station = stations[0]
with head[1]:
    st.selectbox("Day", list(day_name), key="window", label_visibility="collapsed",
                 format_func=lambda x: f"{day_name[x]:%a %d %b %Y} (window {x})")
with head[3], st.popover("Download", width="stretch"):
    for k, name in [("sub_a", "submission_a.csv"), ("sub_b", "submission_b.csv"), ("sub_c", "submission_c.csv")]:
        st.download_button(f"{name}, {len(res[k]):,} rows", res[k].to_csv(index=False).encode(), file_name=name,
                           mime="text/csv", width="stretch", key=f"dl_{k}")

w, date, th = ss.window, day_name[ss.window], res["info"]["threshold"]
S = [station_day(res, w, gs) for gs in stations]
M = model_info(str(MODEL_SETS[ss.used]))
for text in res["info"]["warnings"]:
    show(f'<div class="warn">{ui.esc(text)}</div>')
t_day, t_station, t_model = st.tabs(["Day plan", "One station", "Model checks"], key="tab", on_change="rerun")

# ---------------------------------------------------------------- Day plan: all feeders on one board
with t_day:
    worst = max(S, key=lambda s: s["short"].max())
    n_short = sum(s["short"].max() > 0 for s in S)
    off = sum(int(s["S"].sum()) for s in S)
    crit = sum(int(s["S"][s["f"].critical.values == 1].sum()) for s in S)
    if n_short:
        text = (f"{'All' if n_short == len(S) else n_short} {'stations run' if n_short != 1 else 'station runs'} short of power. "
                f"{worst['gs']} is worst, {worst['short'].max():.1f} MW short at {int(worst['short'].argmax()):02d}:00. ")
    else:
        text = "Every station has enough power on the forecast. "
    text += "No critical feeder is switched off." if crit == 0 else f"{plural(crit, 'critical feeder-hour')} switched off."
    show(ui.lead(f"{date:%A} {date.day} {date:%B %Y}", text))
    flags = sum(int((s["risk"].trip_prob >= th).sum()) for s in S)
    items = [(f"{off} of {sum(s['S'].size for s in S)}", "feeder-hours off"),
             (f"{sum((s['D'] * s['S']).sum() for s in S):,.0f} MWh", "not supplied"),
             (f"{flags} of {sum(len(s['risk']) for s in S)}", "feeder-blocks flagged for trip risk")]
    if S[0]["day"] is not None:
        items.insert(2, (f"about {sum(s['day'].overload_hours for s in S):.0f}", "station-hours may still overload"))
    show(ui.facts(items))

    c1, c2 = st.columns([3.1, 1], gap="medium")
    rows = ""
    for s in S:
        rows += ui.station_row(s["gs"], s["short"], s["p_over"], ALARM)
        for i, (fid, r) in enumerate(s["f"].iterrows()):
            n = int(s["S"][i].sum())
            rows += ui.feeder_row(fid, "critical" if r.critical else r.category, s["S"][i], s["D"][i], f"{n} h" if n else "")
    lg = ui.BOARD_LEGEND + [("MW short before the plan", "background:rgba(var(--bus),.3)")]
    if S[0]["p_over"] is not None:
        lg.append((f"Overload chance {ALARM:.0%} or more after the plan", "box-shadow:inset 0 -4px 0 var(--bad)"))
    with c1:
        show(ui.panel("Who has power, hour by hour",
                      "One row per feeder, one cell per hour. Point at a cell for its demand.",
                      f'<div class="scroll"><div class="wide">{ui.board(rows, "Off")}</div></div>' + ui.legend(lg)))
    with c2:
        body = ""
        if S[0]["p_over"] is not None:
            o = sorted(((s["p_over"][h], s["gs"], h) for s in S for h in range(24)), reverse=True)[:6]
            body += "<h2>Overload watch</h2>" + '<div class="cap">Hours most likely to exceed supply even with the plan.</div>'
            body += ui.table(["Station", "Hour", "Chance"],
                             [[g, f"{h:02d}:00", hot(f"{q * 100:.0f}%", q >= ALARM)] for q, g, h in o])
        top = pd.concat([s["risk"] for s in S]).sort_values("trip_prob", ascending=False).head(10)
        gs_of = {fid: s["gs"] for s in S for fid in s["f"].index}
        body += "<h2>Trip watch</h2>" + f'<div class="cap">Send crews here first. Red is at or above the {th * 100:.1f}% cut-off.</div>'
        body += ui.table(["Feeder", "Hours", "Chance"],
                         [[f"{t.feeder_id} {gs_of[t.feeder_id]}", BLOCKS[int(t.block)],
                           hot(f"{t.trip_prob * 100:.0f}%", t.trip_prob >= th)] for t in top.itertuples()])
        show(f'<div class="panel">{body}</div>')
    for c, gs in zip(st.columns(len(stations)), stations):
        c.button(f"Open {gs}", key=f"open_{gs}", on_click=open_station, args=(gs,), width="stretch")

# ---------------------------------------------------------------- One station: demand, plan and risk on one hour axis
with t_station:
    st.segmented_control("Grid station", stations, key="station", required=True, label_visibility="collapsed")
    s = S[stations.index(ss.station)]
    f, D, Sh = s["f"], s["D"], s["S"]
    n_short = int((s["short"] > 0).sum())
    if n_short:
        text = (f"Demand is above supply in {plural(n_short, 'hour')}, by {s['short'].max():.1f} MW at worst "
                f"({int(s['short'].argmax()):02d}:00). ")
    else:
        text = "The forecast stays below supply all day. "
    text += f"The plan switches feeders off for {plural(int(Sh.sum()), 'feeder-hour')} in total."
    if s["day"] is not None:
        n = s["day"].overload_hours
        text += (" An overload is unlikely after that." if n < 0.25
                 else f" With usual forecast errors, expect about {n:.1f} overload hour{'' if f'{n:.1f}' == '1.0' else 's'} after that.")
    show(ui.lead(f"{s['gs']}, {date:%A} {date.day} {date:%B}", text))

    mwh = (D * Sh).sum(1)
    rows = ""
    if s["p_over"] is not None:
        rows += ui.heading_row("Chance of overload after the plan") + ui.chance_row(s["p_over"], ALARM)
    rows += ui.heading_row("Shedding plan")
    for i, (fid, r) in enumerate(f.iterrows()):
        n = int(Sh[i].sum())
        rows += ui.feeder_row(fid, "critical" if r.critical else r.category, Sh[i], D[i], f"{n} h" if n else "")
    rows += ui.heading_row("Chance of a trip, per 6 hours")
    piv = s["risk"].pivot_table(index="feeder_id", columns="block", values="trip_prob").reindex(columns=range(4))
    for fid, row in piv.iterrows():
        rows += ui.risk_row(fid, row.values, th)
    lg = [("Demand forecast", "border-top:2px dashed var(--accent);height:0;vertical-align:.25rem"),
          ("Load after the plan", "border-top:4px solid var(--accent);height:0;vertical-align:.2rem"),
          ("Available supply", "border-top:3px solid var(--surge);height:0;vertical-align:.2rem")]
    if s["lo"] is not None:
        lg.append(("Usual range of demand", "background:rgba(var(--bus),.2)"))
    lg += ui.BOARD_LEGEND + [("Above the alarm level", "box-shadow:inset 0 0 0 2px var(--bad)")]
    show(ui.panel("Demand, plan and risk",
                  "Every row shares the same 24 hours. The usual range comes from past forecast errors.",
                  f'<div class="scroll"><div class="wide">{ui.to_html(ui.station_chart(P, s["total"], s["A"], s["after"], s["lo"], s["hi"]), exact=True)}'
                  f'{ui.board(rows, "Off", tall=True)}</div></div>' + ui.legend(lg)))
    cost = res["cost"][(res["cost"].window_id == w) & (res["cost"].grid_station == s["gs"])].iloc[0]
    cap = f"Plan cost {cost.total:.0f} if the forecast is exact"
    cap += f", {s['day'].cost_mean:.0f} on average with usual forecast errors." if s["day"] is not None else "."
    show(ui.panel(f"Feeders on {s['gs']}", cap, '<div class="scroll">' + ui.table(
        ["Feeder", "Type", "Priority weight", "Capacity, MW", "Peak demand, MW", "Peak vs capacity", "Hours off", "MWh not supplied"],
        [[fid, r.category + (", critical" if r.critical else ""), f"{r.priority_weight:g}", f"{r.capacity_mw:.2f}",
          f"{D[i].max():.2f}", hot(f"{D[i].max() / r.capacity_mw * 100:.0f}%", D[i].max() > r.capacity_mw),
          int(Sh[i].sum()), f"{mwh[i]:.1f}"] for i, (fid, r) in enumerate(f.iterrows())], left=2) + "</div>"))

# ---------------------------------------------------------------- Model checks (from the models folder)
with t_model:
    bcv, acv, C = M["b"]["cv"], M["a"]["cv"], M["c"]
    pick = lambda fo: next(bcv[f"{k}|{fo}"] for k in ["final", "blend", "raw"] if f"{k}|{fo}" in bcv)
    rm, r2 = [pick(fo)["rmse"] for fo in FOLDS], [pick(fo)["r2"] for fo in FOLDS]
    rb = [M["b"]["baseline_lag7"][fo] for fo in FOLDS]
    au = [acv[f"{M['a']['chosen']}|{fo}"]["auc"] for fo in FOLDS]
    f1 = [M["a"]["metrics_at_threshold"][fo]["f1"] for fo in FOLDS]
    c_final = C.get("risk_validation", {}).get("cost", C.get("cost"))
    show(ui.lead("How far to trust these numbers",
                 "Tested on two periods the models had not seen: July to October 2025, the same season as the test, "
                 "and May to June 2026."))
    show(ui.facts([(f"{rm[0]:.2f} and {rm[1]:.2f} MW", f"demand error per feeder-hour, R² {r2[0]:.2f} and {r2[1]:.2f}"),
                   (f"{au[0]:.2f} and {au[1]:.2f}", f"trip ranking (AUC), F1 {f1[0]:.2f} and {f1[1]:.2f}"),
                   *([(f"{(1 - c_final / C['no_shed']) * 100:.0f}% lower", "plan cost than with no shedding")] if c_final else []),
                   (f"{res['info']['seconds']:.0f} s", f"for {res['info']['windows']} days, with {M['size']:.1f} MB of saved models ({ss.used})")]))
    names = list(FOLDS.values())
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        show(ui.panel("Demand error, MW", "Lower is better. Baseline: the same hour one week earlier.",
                      ui.to_html(ui.bar_pair(P, names, rb, rm, 1.25, 0.25))))
        if M["b"].get("steps"):
            show(ui.panel("How the demand error came down", "Mean of both test periods, MW, after each step.",
                          ui.to_html(ui.hbars(P, [(n, (x + y) / 2) for n, x, y in M["b"]["steps"]], P["accent"], "{:.3f}"))))
        else:
            show(ui.panel("What drives the demand forecast", "Share of the model’s gain, top 8.",
                          ui.to_html(ui.hbars(P, [(FEATURE_NAMES.get(k, k), v) for k, v in list(M["b"]["top_features"].items())[:8]],
                                              P["accent"]))))
    with c2:
        show(ui.panel("Trip ranking, AUC", "Higher is better, 0.5 is a coin toss. Baseline: trips in the last 7 days.",
                      ui.to_html(ui.bar_pair(P, names, [BASE_AUC[fo] for fo in FOLDS], au, 1.0, 0.25))))
        if M.get("hazard"):
            show(ui.panel("What makes a trip more likely", "Times more likely in one hour, everything else equal.",
                          ui.to_html(ui.hbars(P, M["hazard"], P["accent"], "{:.1f}×"))))
        else:
            show(ui.panel("What drives the trip risk", "Share of the model’s gain, top 8.",
                          ui.to_html(ui.hbars(P, [(FEATURE_NAMES.get(k, k), v) for k, v in M["top_a"]], P["accent"]))))
    if C.get("steps"):
        show(ui.panel("How the shedding cost came down",
                      f"Total cost in thousands on {C['station_days']} past station-days. With no shedding it is {C['no_shed'] / 1000:.0f} thousand.",
                      ui.to_html(ui.hbars(P, [(n, v / 1000) for n, v in C["steps"]], P["accent"], "{:.0f}", size=(11, 2.4)))))
    if C.get("costs"):
        sp = C.get("spread", 0.0)
        curves = []
        for x, name in [(sp, "Simple planner, cuts spread over feeders"), (0.0, "Simple planner")]:
            pts = sorted((float(k.split("|")[0]), v) for k, v in C["costs"].items() if float(k.split("|")[1]) == x)
            if pts and not (curves and x == sp):
                curves.append((name, [a for a, _ in pts], [b for _, b in pts]))
        show(ui.panel("Shedding cost by safety margin",
                      f"Total cost on {C['station_days']} past station-days. No shedding costs {C['no_shed'] / 1000:.0f} thousand; "
                      f"the simple planner with a perfect forecast costs {C['oracle'] / 1000:.0f} thousand.",
                      ui.to_html(ui.margin_chart(P, curves, c_final if C.get("risk_validation") else None))))
