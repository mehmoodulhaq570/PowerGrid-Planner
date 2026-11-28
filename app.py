"""FEEDER-24 Control Room (Streamlit). Design: design/app_mockup.html.

Run:  streamlit run app.py
Pick any test-style folder, press Run models. Only saved models are used (src/predict.py); nothing is retrained.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402
import ui  # noqa: E402

MODELS = ROOT / "models"
BLOCKS = ["00–06", "06–12", "12–18", "18–24"]
STEPS = ["Clean folder", "Build features", "Task B forecast", "Task A risk", "Task C plan"]
# Baselines from src/check_features.py (lag-7 demand, trips in last 7 days); RMSE baselines are in task_b_meta.json.
BASE_AUC = {"A_JulOct2025": 0.685, "B_MayJun2026": 0.700}
PICKUP = 0.12

def show(fig):
    st.markdown(ui.to_html(fig, P), unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _static_img(name, theme, _make):
    return ui.to_html(_make(), ui.PALETTES[theme.lower()])


def show_static(name, make):
    """Charts that only depend on the saved models and the theme: drawn once, then cached."""
    st.markdown(_static_img(name, ss.theme, make), unsafe_allow_html=True)


st.set_page_config(page_title="FEEDER-24 Control Room", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def model_info():
    a = json.loads((MODELS / "task_a_meta.json").read_text())
    b = json.loads((MODELS / "task_b_meta.json").read_text())
    c = json.loads((MODELS / "task_c.json").read_text())
    size = sum(f.stat().st_size for f in MODELS.glob("task_*"))
    return a, b, c, size / 1e6


def folder_key(folder: str):
    p = Path(folder)
    return tuple(sorted((f.name, f.stat().st_mtime) for f in p.glob("*.csv"))) if p.is_dir() else ()


@st.cache_data(show_spinner=False, max_entries=3)
def run_cached(folder: str, _key):
    return predict.run(folder, None, log=lambda m: None)


def station_day(det, w, gs):
    """Arrays for one station and window: demand, shed plan, supply, load after shedding (with pick-up)."""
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
    return dict(f=f, D=D, S=S, A=A, total=D.sum(0), after=after)


def station_summary(res, w):
    det, risk, cost = res["detail"], res["risk"], res["cost"]
    th = res["info"]["threshold"]
    out = []
    for gs in sorted(det.grid_station.unique()):
        s = station_day(det, w, gs)
        r = risk[(risk.window_id == w) & risk.feeder_id.isin(s["f"].index)]
        c = cost[(cost.window_id == w) & (cost.grid_station == gs)]
        short = np.clip(s["total"] - s["A"], 0, None)
        out.append(dict(gs=gs, n=len(s["f"]), cap=s["f"].capacity_mw.sum(), total=s["total"], avail=s["A"],
                        short=short, peak_short=short.max(), shed_fh=int(s["S"].sum()),
                        max_risk=r.trip_prob.max(), flags=int((r.trip_prob >= th).sum()),
                        n_blocks=len(r), overload=int(c.n_overload.sum())))
    return out


# ---------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("theme", "Dark")
ss.setdefault("res", None)
ss.setdefault("station", "GS1")
ss.setdefault("tab", "Overview")


def open_station(gs):
    ss.station = gs
    ss.tab = "Forecast"


P = ui.PALETTES[ss.theme.lower()]
st.markdown(ui.css(P), unsafe_allow_html=True)
A_META, B_META, C_META, MODEL_MB = model_info()
res = ss.res

# ---------------------------------------------------------------- header
h1, h2, h3 = st.columns([5, 4, 1.4], vertical_alignment="center")
h1.markdown('<div class="hdr"><div class="logo">F</div><div><h1>FEEDER-24 Control Room</h1>'
            '<div class="crumbs">Demand forecast · Trip risk · Load-shedding plan</div></div></div>',
            unsafe_allow_html=True)
h2.markdown('<div class="badges"><span class="badge ok">Saved models · no retraining</span>'
            '<span class="badge ok">No external data</span></div>', unsafe_allow_html=True)
h3.segmented_control("Theme", ["Light", "Dark"], key="theme", required=True, label_visibility="collapsed")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-h">Input</div>', unsafe_allow_html=True)
    folder = st.text_input("Test folder", value=str(ROOT / "dataset" / "raw" / "test"))
    clicked = st.button("Run models", type="primary", width="stretch")
    auto = st.query_params.get("run") == "1" and res is None and not ss.get("auto_done")   # ?run=1 runs on open
    if clicked or auto:
        ss.auto_done = True
        problems = predict.check_folder(Path(folder)) if Path(folder).is_dir() else [f"folder not found: {folder}"]
        if problems:
            ss.res, ss.error = None, "; ".join(problems)
        else:
            try:
                with st.spinner("Running saved models…"):
                    ss.res, ss.error = run_cached(folder, folder_key(folder)), None
            except Exception as e:  # shown to the user, app keeps running
                ss.res, ss.error = None, f"{type(e).__name__}: {e}"
        st.rerun()
    if ss.get("error"):
        st.error(ss.error)
    if res is not None:
        st.markdown(f'<div class="status"><span class="dot"></span>Done in {res["info"]["seconds"]} s</div>'
                    '<ul class="steps">' + "".join(f"<li>{s}</li>" for s in STEPS) + "</ul>",
                    unsafe_allow_html=True)

    st.markdown('<div class="side-h">View</div>', unsafe_allow_html=True)
    if res is not None:
        det = res["detail"]
        stations = sorted(det.grid_station.unique())
        nf = det.groupby("grid_station").feeder_id.nunique()
        st.selectbox("Grid station", stations, key="station", format_func=lambda g: f"{g} ({nf[g]} feeders)")
        days = det[["window_id", "date"]].drop_duplicates().sort_values("window_id")
        day_lbl = {int(r.window_id): f"Window {int(r.window_id)} · {pd.Timestamp(r.date):%d %b %Y}"
                   for r in days.itertuples()}
        st.selectbox("Day", list(day_lbl), key="window", format_func=day_lbl.get)
    else:
        st.selectbox("Grid station", ["—"], disabled=True)
        st.selectbox("Day", ["—"], disabled=True)

    st.markdown('<div class="side-h">Downloads</div>', unsafe_allow_html=True)
    for k, name in [("sub_a", "submission_a.csv"), ("sub_b", "submission_b.csv"), ("sub_c", "submission_c.csv")]:
        data = res[k].to_csv(index=False).encode() if res is not None else b""
        rows = f"{len(res[k]):,} rows" if res is not None else ""
        st.download_button(f"{name}   {rows}", data, file_name=name, mime="text/csv", disabled=res is None,
                           width="stretch", key=f"dl_{k}")

# ---------------------------------------------------------------- top KPIs (validation numbers from models/)
bcv, acv = B_META["cv"], A_META["cv"]
folds = ["A_JulOct2025", "B_MayJun2026"]
rm = [bcv[f"blend|{f}"]["rmse"] if f"blend|{f}" in bcv else bcv[f"raw|{f}"]["rmse"] for f in folds]
rb = [B_META["baseline_lag7"][f] for f in folds]
au = [acv[f"{A_META['chosen']}|{f}"]["auc"] for f in folds]
saving = 1 - C_META["cost"] / C_META["no_shed"]
st.markdown(ui.kpis([
    ui.kpi("Demand RMSE (val.)", f"{rm[0]:.2f} <small>/ {rm[1]:.2f} MW</small>",
           f"−{(1 - rm[0] / rb[0]) * 100:.0f}% / −{(1 - rm[1] / rb[1]) * 100:.0f}% vs baseline", up=True),
    ui.kpi("Trip AUC (val.)", f"{au[0]:.2f} <small>/ {au[1]:.2f}</small>",
           f"+{au[0] - BASE_AUC[folds[0]]:.2f} / +{au[1] - BASE_AUC[folds[1]]:.2f} vs baseline", up=True),
    ui.kpi("Plan cost vs no shedding", f"−{saving * 100:.0f}%", f"margin {C_META['margin']:.2f} on validation", up=True),
    ui.kpi("Full run time", f"{res['info']['seconds']:.0f} <small>s</small>" if res else "—",
           f"{res['info']['windows']} windows, {res['detail'].feeder_id.nunique()} feeders" if res else "press Run models"),
    ui.kpi("Model size", f"{MODEL_MB:.1f} <small>MB</small>",
           f"{len(B_META.get('members', [1])) + len(A_META.get('files', [1]))} LightGBM models"),
]), unsafe_allow_html=True)

TABS = ["Overview", "Forecast", "Trip risk", "Shedding plan", "Model performance"]
t0, t1, t2, t3, t4 = st.tabs(TABS, key="tab", on_change="rerun")


def need_run():
    st.markdown('<div class="empty"><b>No results yet</b><br><br>Pick a test-style folder in the sidebar '
                'and press <b>Run models</b>.<br>The saved models produce the forecast, trip risk and '
                'shedding plan for every station and day.</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- Overview
with t0:
    if res is None:
        need_run()
    else:
        w = ss.window
        S = station_summary(res, w)
        worst = max(S, key=lambda s: s["peak_short"])
        st.markdown(ui.kpis([
            ui.kpi("Stations needing shedding", f"{sum(s['peak_short'] > 0 for s in S)} <small>of {len(S)}</small>",
                   "on the forecast day"),
            ui.kpi("Worst shortfall", f"{worst['peak_short']:.1f} <small>MW</small>", worst["gs"]),
            ui.kpi("Feeder-hours shed", sum(s["shed_fh"] for s in S), f"all stations, {sum(s['n'] for s in S) * 24} possible"),
            ui.kpi("Trip flags", sum(s["flags"] for s in S), f"of {sum(s['n_blocks'] for s in S)} feeder-blocks"),
            ui.kpi("Overload hours", sum(s["overload"] for s in S), "after the plan, on the forecast",
                   color="var(--good)" if sum(s["overload"] for s in S) == 0 else "var(--bad)"),
        ]), unsafe_allow_html=True)
        cols = st.columns(len(S))
        for c, s in zip(cols, S):
            if s["peak_short"] == 0:
                chip = '<span class="chip ok">Margin shedding only</span>' if s["shed_fh"] else '<span class="chip ok">Enough power</span>'
            else:
                chip = '<span class="chip bad">Large shortfall</span>' if s["peak_short"] > 6 else '<span class="chip shed">Shedding needed</span>'
            c.markdown(
                f'<div class="st"><div class="top"><span class="name">{s["gs"]}</span>{chip}</div>'
                f'<div class="meta">{s["n"]} feeders · {s["cap"]:.1f} MW capacity</div>'
                f'{ui.sparkline(s["total"], s["avail"], s["short"])}<div class="stats">'
                f'<div>Peak shortfall<b style="color:{"var(--warn)" if s["peak_short"] else "var(--good)"}">{s["peak_short"]:.1f} MW</b></div>'
                f'<div>Hours shed<b>{s["shed_fh"]}</b></div>'
                f'<div>Max trip risk<b style="color:{"var(--bad)" if s["flags"] else "inherit"}">{s["max_risk"]:.2f}</b></div>'
                f'<div>Trip flags<b>{s["flags"]} <span style="font-size:11px;color:var(--muted);font-weight:400">of {s["n_blocks"]}</span></b></div>'
                f'</div></div>', unsafe_allow_html=True)
            c.button(f"Open {s['gs']} detail →", key=f"open_{s['gs']}", on_click=open_station, args=(s["gs"],),
                     width="stretch")
        strip = ("<table class='grid'><tr><th style='width:52px'></th>" + "".join(f"<th>{h}</th>" for h in range(24)) + "</tr>")
        for s in S:
            strip += f"<tr><td class='name' style='width:52px'><b>{s['gs']}</b></td>"
            for h in range(24):
                v = s["short"][h]
                if v <= 0:
                    strip += f"<td class='on' title='{s['gs']} hour {h}: enough power'></td>"
                else:
                    a = min(v / 8, 1)
                    strip += (f"<td class='short' style='background:color-mix(in srgb, var(--bad) {25 + a * 75:.0f}%, var(--warn))'"
                              f" title='{s['gs']} hour {h}: {v:.1f} MW short'>{v:.1f}</td>")
            strip += "</tr>"
        st.markdown(f'<div class="card"><h2>Supply shortfall by station and hour</h2>'
                    f'<div class="cap">Forecast demand minus available power, MW short before shedding · grey = enough power</div>'
                    f'{strip}</table></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- station views
if res is not None:
    w, gs = ss.window, ss.station
    sd = station_day(res["detail"], w, gs)
    f, D, Sh = sd["f"], sd["D"], sd["S"]
    th = res["info"]["threshold"]
    day = day_lbl[w]

with t1:
    if res is None:
        need_run()
    else:
        band = float(np.sqrt(len(f)) * rm[1])
        st.markdown(f'<div class="h2">Station demand vs available power</div><div class="cap">{gs} · {day} · '
                    f'sum of {len(f)} feeder forecasts · band = ±1 validation RMSE per feeder ({rm[1]:.2f} MW)</div>',
                    unsafe_allow_html=True)
        show(ui.station_chart(P, sd["total"], sd["A"], band=band))
        st.markdown(ui.legend([("Forecast demand", "background:var(--accent)"),
                               ("Uncertainty band", "background:var(--accent);opacity:.25"),
                               ("Available power", "background:var(--warn)"),
                               ("Hour needs shedding", "background:var(--bad)")]), unsafe_allow_html=True)
        rows = "".join(
            f"<tr><td>{fid} {'<span class=pill>critical</span>' if r.critical else ''}</td><td style='text-align:left'>{r.category}</td>"
            f"<td>{r.priority_weight:.1f}</td><td>{r.capacity_mw:.2f}</td><td>{D[i].max():.2f}</td>"
            f"<td>{D[i].max() / r.capacity_mw * 100:.0f}%</td><td>{D[i].sum():.1f}</td></tr>"
            for i, (fid, r) in enumerate(f.iterrows()))
        st.markdown(f'<div class="card"><h2>Feeders on {gs}</h2><div class="cap">Static data from feeders.csv, forecast from Task B</div>'
                    f"<table class='t'><tr><th>Feeder</th><th style='text-align:left'>Type</th><th>Weight</th><th>Capacity MW</th>"
                    f"<th>Peak MW</th><th>Peak / cap.</th><th>Daily MWh</th></tr>{rows}</table></div>", unsafe_allow_html=True)

with t2:
    if res is None:
        need_run()
    else:
        r = res["risk"][(res["risk"].window_id == w) & res["risk"].feeder_id.isin(f.index)]
        piv = r.pivot_table(index="feeder_id", columns="block", values="trip_prob").reindex(columns=range(4))
        heat = "<table class='heat'><tr><th style='text-align:left'>Feeder</th>" + "".join(f"<th>{b}</th>" for b in BLOCKS) + "</tr>"
        for fid, row in piv.iterrows():
            heat += f"<tr><td style='text-align:left;font-weight:600'>{fid}</td>"
            for p in row.values:
                a = min(p / 0.4, 1) * 0.85 + 0.05
                heat += (f"<td class='{'flag' if p >= th else ''}' style='background:rgba(var(--risk-rgb),{a:.2f});"
                         f"{'color:#fff' if a > 0.55 else ''}'>{p:.2f}</td>")
            heat += "</tr>"
        top = r.sort_values("trip_prob", ascending=False).head(8)
        toprows = "".join(f"<tr><td>{t.feeder_id}</td><td>{BLOCKS[int(t.block)]}</td><td>{t.trip_prob:.3f}</td>"
                          f"<td style='color:{'var(--bad)' if t.trip_prob >= th else 'var(--muted)'}'>{int(t.trip_prob >= th)}</td></tr>"
                          for t in top.itertuples())
        c1, c2 = st.columns(2)
        c1.markdown(f'<div class="card"><h2>Trip probability by 6-hour block</h2><div class="cap">{gs} · {day} · outlined = '
                    f'at or above cut-off {th:.3f} (trip_flag = 1)</div>{heat}</table>'
                    f'<div class="scale">0.00 <span class="bar"></span> 0.40+</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="card"><h2>Highest-risk blocks</h2><div class="cap">Sorted by trip_prob, for crew planning</div>'
                    f"<table class='t'><tr><th>Feeder</th><th>Block</th><th>trip_prob</th><th>Flag</th></tr>{toprows}</table></div>",
                    unsafe_allow_html=True)

with t3:
    if res is None:
        need_run()
    else:
        c = res["cost"][(res["cost"].window_id == w) & (res["cost"].grid_station == gs)].iloc[0]
        w8 = f.priority_weight.values
        shed_mwh = (D * Sh).sum(1)
        n_over = int((sd["after"] > sd["A"] + 1e-9).sum())
        st.markdown(ui.kpis([
            ui.kpi("Shed energy", f"{shed_mwh.sum():.1f} <small>MWh</small>", "planned off hours"),
            ui.kpi("Plan cost (replay)", f"{c.total:.1f}", "if the forecast is exact"),
            ui.kpi("Overload hours", n_over, "on the forecast", color="var(--good)" if n_over == 0 else "var(--bad)"),
            ui.kpi("Feeder-hours shed", int(Sh.sum()), f"of {len(f) * 24}"),
            ui.kpi("Safety margin", f"{C_META['margin'] * 100:.0f} <small>%</small>", "chosen on validation"),
        ]), unsafe_allow_html=True)
        grid = "<table class='grid'><tr><th style='width:96px'></th>" + "".join(f"<th>{h}</th>" for h in range(24)) + \
               "<th style='width:52px'>MWh</th><th style='width:52px'>Cost</th></tr>"
        for i, (fid, r) in enumerate(f.iterrows()):
            grid += f"<tr><td class='name'>{fid} <span style='color:var(--muted)'>w {r.priority_weight:g}</span></td>"
            for h in range(24):
                cls = "crit" if r.critical else "off" if Sh[i, h] else "pick" if h and Sh[i, h - 1] else "on"
                grid += f"<td class='{cls}' title='{fid} hour {h}: {D[i, h]:.2f} MW'></td>"
            grid += f"<td class='sum'>{shed_mwh[i]:.1f}</td><td class='sum'>{shed_mwh[i] * w8[i]:.1f}</td></tr>"
        st.markdown(f'<div class="card"><h2>Shed plan, feeder × hour</h2><div class="cap">{gs} · {day} · cheapest weight × MW '
                    f'first, critical feeders never shed</div>{grid}</table>'
                    + ui.legend([("On", "background:var(--cell)"), ("Shed", "background:var(--accent)"),
                                 ("First hour back (pick-up)", "background:var(--cell);box-shadow:inset 0 0 0 2px var(--warn)"),
                                 ("Critical", "background:var(--crit)")]) + "</div>", unsafe_allow_html=True)
        st.markdown('<div class="h2">Station load after shedding</div><div class="cap">Includes pick-up in the first hour back '
                    '(×1.12 / 1.24 / 1.36)</div>', unsafe_allow_html=True)
        show(ui.station_chart(P, sd["total"], sd["A"], after=sd["after"]))
        st.markdown(ui.legend([("Before shedding", "background:var(--muted)"), ("After shedding", "background:var(--accent)"),
                               ("Available power", "background:var(--warn)")]), unsafe_allow_html=True)

# ---------------------------------------------------------------- Model performance (all from models/*.json)
with t4:
    st.markdown('<div class="note">All numbers on this tab are read from models/task_*_meta.json and models/task_c.json. '
                'Two time-based validation folds: A = Jul–Oct 2025, B = May–Jun 2026.</div>', unsafe_allow_html=True)
    m = A_META["metrics_at_threshold"]
    r2 = [bcv[f"blend|{f}"]["r2"] if f"blend|{f}" in bcv else bcv[f"raw|{f}"]["r2"] for f in folds]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f'<div class="h2">Task B · Demand RMSE</div><div class="cap">Lower is better · LightGBM blend vs lag-7 baseline</div>'
                    f'<div class="vs"><div>Fold A<b class="up">{rm[0]:.3f}</b></div><div>Fold B<b class="up">{rm[1]:.3f}</b></div>'
                    f'<div>R²<b>{r2[0]:.2f} / {r2[1]:.2f}</b></div></div>', unsafe_allow_html=True)
        show_static("rmse", lambda: ui.bar_pair(P, ["Fold A", "Fold B"], rb, rm, 1.0, 0.25))
    with c2:
        st.markdown(f'<div class="h2">Task A · Trip AUC</div><div class="cap">Higher is better · LightGBM vs trips-last-7-days baseline</div>'
                    f'<div class="vs"><div>Fold A<b class="up">{au[0]:.3f}</b></div><div>Fold B<b class="up">{au[1]:.3f}</b></div>'
                    f'<div>F1 at {A_META["threshold"]:.3f}<b>{m[folds[0]]["f1"]:.2f} / {m[folds[1]]["f1"]:.2f}</b></div></div>',
                    unsafe_allow_html=True)
        show_static("auc", lambda: ui.bar_pair(P, ["Fold A", "Fold B"], [BASE_AUC[f] for f in folds], au, 1.0, 0.25))
    curves = []
    for sp, name in [(C_META.get("spread", 0.0), f"spread {C_META.get('spread', 0.0):g} (chosen)"), (0.0, "spread 0")]:
        pts = sorted((float(k.split("|")[0]), v) for k, v in C_META["costs"].items() if float(k.split("|")[1]) == sp)
        if pts and name not in [c[0] for c in curves]:
            curves.append((name, [x for x, _ in pts], [y for _, y in pts]))
    st.markdown(f'<div class="h2">Task C · Plan cost vs safety margin</div><div class="cap">Replay cost on validation, both folds pooled · '
                f'chosen margin {C_META["margin"]:.2f} · no shedding = {C_META["no_shed"] / 1000:.0f}k, '
                f'perfect foresight = {C_META["oracle"] / 1000:.0f}k</div>', unsafe_allow_html=True)
    show_static("margin", lambda: ui.margin_chart(P, curves, C_META["margin"], C_META["cost"]))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="h2">Task B · Top features</div><div class="cap">Share of gain</div>', unsafe_allow_html=True)
        show_static("fb", lambda: ui.hbars(P, list(B_META["top_features"].items())[:8], P["accent"]))
    with c2:
        st.markdown('<div class="h2">Task A · Top features</div><div class="cap">Share of gain</div>', unsafe_allow_html=True)
        show_static("fa", lambda: ui.hbars(P, list(A_META["top_features"].items())[:8], P["accent2"]))
