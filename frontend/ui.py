"""Look of the Streamlit app: light/dark palettes, CSS, small HTML blocks and matplotlib charts.

Design: docs/design/app_mockup.html. Charts use src/plot_style.py (serif, bold labels, dashed grid).
"""
from __future__ import annotations

import html

import matplotlib.pyplot as plt
import numpy as np

from plot_style import style

PALETTES = {
    "dark": dict(bg="#0b1220", panel="#0f1a2e", card="#13213a", cell="#1b2b47", line="#22324f",
                 text="#e6edf7", muted="#8b9bb4", accent="#2dd4bf", accent2="#60a5fa", warn="#fbbf24",
                 bad="#f87171", good="#34d399", risk="248,113,113", base="#475569",
                 crit="rgba(52,211,153,.18)", on_accent="#0b1220"),
    "light": dict(bg="#f4f6fa", panel="#ffffff", card="#ffffff", cell="#e8edf4", line="#dfe5ee",
                  text="#0f172a", muted="#5b6b82", accent="#0d9488", accent2="#2563eb", warn="#d97706",
                  bad="#dc2626", good="#059669", risk="220,38,38", base="#cbd5e1",
                  crit="rgba(5,150,105,.14)", on_accent="#ffffff"),
}


def css(p: dict) -> str:
    """Whole-app CSS. Streamlit widgets are restyled so both themes look like the mockup."""
    return f"""<style>
:root {{ --bg:{p['bg']}; --panel:{p['panel']}; --card:{p['card']}; --cell:{p['cell']}; --line:{p['line']};
  --text:{p['text']}; --muted:{p['muted']}; --accent:{p['accent']}; --accent-2:{p['accent2']}; --warn:{p['warn']};
  --bad:{p['bad']}; --good:{p['good']}; --risk-rgb:{p['risk']}; --crit:{p['crit']}; }}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{ background: var(--bg); color: var(--text); }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
[data-testid="stSidebar"] > div:first-child {{ background: var(--panel); border-right: 1px solid var(--line); }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div {{ color: inherit; }}
[data-testid="stSidebar"] * {{ color: var(--text); }}
[data-testid="stWidgetLabel"] p {{ color: var(--muted) !important; font-size: 13px; }}
.stTextInput input, [data-baseweb="select"] > div {{ background: var(--bg) !important; color: var(--text) !important;
  border-color: var(--line) !important; border-radius: 8px !important; }}
[data-baseweb="popover"] ul, [data-baseweb="popover"] li {{ background: var(--panel) !important; color: var(--text) !important; }}
.stButton button, .stDownloadButton button {{ background: transparent; color: var(--text); border: 1px solid var(--line);
  border-radius: 8px; width: 100%; justify-content: space-between; }}
.stButton button:hover, .stDownloadButton button:hover {{ border-color: var(--accent); color: var(--accent); }}
.stButton button[kind="primary"] {{ background: var(--accent); color: {p['on_accent']}; border: 0; font-weight: 700;
  justify-content: center; }}
.stButton button[kind="primary"] p {{ color: {p['on_accent']} !important; }}
.stButton button:disabled, .stDownloadButton button:disabled {{ opacity: .45; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ background: none; color: var(--muted); padding: 10px 14px; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ color: var(--text); font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: var(--accent); }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
[data-testid="stButtonGroup"] button, [data-testid="stSegmentedControl"] button {{ background: transparent !important;
  color: var(--muted) !important; border-color: var(--line) !important; }}
[data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stSegmentedControl"] button[kind$="Active"]
  {{ background: var(--accent) !important; border-color: var(--accent) !important; }}
[data-testid="stButtonGroup"] button[kind$="Active"] *, [data-testid="stSegmentedControl"] button[kind$="Active"] *
  {{ color: {p['on_accent']} !important; font-weight: 700; }}
[data-testid="stStatusWidget"] {{ display: none; }}
[data-testid="stExpander"] {{ background: var(--card); border-color: var(--line); border-radius: 12px; }}

.hdr {{ display:flex; align-items:center; gap:14px; }}
.logo {{ width:34px; height:34px; border-radius:9px; background:var(--accent); display:grid; place-items:center;
  color:{p['on_accent']}; font-weight:800; font-size:18px; }}
.hdr h1 {{ font-family:"Times New Roman",Times,serif; font-size:24px; margin:0; padding:0; color:var(--text); }}
.crumbs {{ color:var(--muted); font-size:13px; }}
.badges {{ display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap; padding-top:6px; }}
.badge {{ font-size:12px; padding:3px 10px; border-radius:999px; border:1px solid var(--line); color:var(--muted); white-space:nowrap; }}
.badge.ok {{ color:var(--good); border-color:color-mix(in srgb, var(--good) 40%, transparent); }}
.side-h {{ font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted) !important; margin:18px 0 4px; font-weight:600; }}
.status {{ font-size:13px; color:var(--good) !important; display:flex; gap:6px; align-items:center; margin-top:6px; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:var(--good); box-shadow:0 0 0 3px color-mix(in srgb, var(--good) 25%, transparent); }}
.steps {{ margin:4px 0 0; padding:0; list-style:none; font-size:12px; color:var(--muted) !important; }}
.steps li {{ font-size:12px !important; margin:0 !important; color:var(--muted) !important; }}
.stDownloadButton button p, .stButton button p {{ font-size:13px !important; }}
.steps li::before {{ content:"\\2713  "; color:var(--good); }}

.kpis {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:12px; margin:6px 0 14px; }}
.kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px 14px; }}
.kpi .k {{ font-size:12px; color:var(--muted); }}
.kpi .v {{ font-size:24px; font-weight:700; margin-top:2px; color:var(--text); }}
.kpi .v small {{ font-size:13px; font-weight:400; color:var(--muted); }}
.kpi .d {{ font-size:12px; color:var(--muted); }}
.kpi .d.up {{ color:var(--good); }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:14px; overflow-x:auto; }}
.card h2, .h2 {{ font-family:"Times New Roman",Times,serif; font-size:18px; font-weight:bold; margin:0 0 2px; padding:0; color:var(--text); }}
.cap {{ font-size:12px; color:var(--muted); margin-bottom:10px; }}
.note {{ font-size:12px; color:var(--muted); margin:2px 0 10px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:16px; font-size:12px; color:var(--muted); margin-top:8px; }}
.sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
table.t {{ border-collapse:collapse; width:100%; font-size:13px; color:var(--text); }}
table.t th, table.t td {{ padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; font-variant-numeric:tabular-nums; border-left:0; border-right:0; border-top:0; }}
table.t th:first-child, table.t td:first-child {{ text-align:left; }}
table.t th {{ color:var(--muted); font-weight:600; font-size:12px; }}
.pill {{ font-size:11px; padding:1px 7px; border-radius:999px; background:var(--crit); color:var(--good); }}
table.heat {{ border-collapse:separate; border-spacing:3px; width:100%; font-size:13px; }}
table.heat td {{ text-align:center; border-radius:6px; padding:6px 8px; color:var(--text); border:0; }}
table.heat td.flag {{ box-shadow:inset 0 0 0 2px var(--bad); font-weight:700; }}
table.heat th {{ color:var(--muted); font-weight:600; font-size:12px; border:0; }}
.scale {{ display:flex; align-items:center; gap:8px; font-size:12px; color:var(--muted); margin-top:10px; }}
.scale .bar {{ width:180px; height:10px; border-radius:5px; background:linear-gradient(90deg, rgba(var(--risk-rgb),.05), rgba(var(--risk-rgb),.85)); }}
table.grid {{ border-collapse:separate; border-spacing:2px; font-size:11px; width:100%; table-layout:fixed; min-width:820px; }}
table.grid th {{ color:var(--muted); font-weight:400; text-align:center; border:0; padding:0; }}
table.grid td {{ height:22px; border-radius:4px; border:0; padding:0; }}
table.grid td.name {{ text-align:left; font-size:13px; white-space:nowrap; color:var(--text); width:96px; }}
table.grid td.on {{ background:var(--cell); }}
table.grid td.off {{ background:var(--accent); }}
table.grid td.pick {{ background:var(--cell); box-shadow:inset 0 0 0 2px var(--warn); }}
table.grid td.crit {{ background:var(--crit); }}
table.grid td.sum {{ color:var(--muted); text-align:right; padding-right:6px; width:52px; font-size:12px; }}
table.grid td.short {{ color:#fff; text-align:center; font-size:11px; }}
.stations {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:12px; }}
.st {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px 10px; }}
.st .top {{ display:flex; justify-content:space-between; align-items:center; gap:6px; }}
.st .name {{ font-family:"Times New Roman",Times,serif; font-size:19px; font-weight:bold; color:var(--text); }}
.st .meta {{ font-size:12px; color:var(--muted); margin-bottom:6px; }}
.chip {{ font-size:11px; font-weight:600; padding:2px 9px; border-radius:999px; white-space:nowrap; }}
.chip.ok {{ color:var(--good); background:color-mix(in srgb, var(--good) 15%, transparent); }}
.chip.shed {{ color:var(--warn); background:color-mix(in srgb, var(--warn) 15%, transparent); }}
.chip.bad {{ color:var(--bad); background:color-mix(in srgb, var(--bad) 15%, transparent); }}
.st .stats {{ display:grid; grid-template-columns:1fr 1fr; gap:6px 12px; margin-top:6px; }}
.st .stats div {{ font-size:11px; color:var(--muted); }}
.st .stats b {{ display:block; font-size:16px; color:var(--text); font-variant-numeric:tabular-nums; }}
.vs {{ display:flex; gap:18px; flex-wrap:wrap; margin-bottom:6px; }}
.vs div {{ font-size:13px; color:var(--muted); }}
.vs b {{ display:block; font-size:22px; color:var(--text); }}
.vs b.up {{ color:var(--good); }}
.empty {{ text-align:center; padding:60px 20px; color:var(--muted); border:1px dashed var(--line); border-radius:12px; }}
.empty b {{ color:var(--text); font-size:18px; }}
@media (max-width: 1100px) {{ .kpis, .stations {{ grid-template-columns:repeat(3, minmax(0,1fr)); }} }}
@media (max-width: 700px) {{ .kpis, .stations {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
</style>"""


esc = html.escape


def kpi(k, v, d="", up=False, color=None):
    c = f' style="color:{color}"' if color else ""
    return (f'<div class="kpi"><div class="k">{k}</div><div class="v"{c}>{v}</div>'
            f'<div class="d{" up" if up else ""}">{d}</div></div>')


def kpis(items):
    return '<div class="kpis">' + "".join(items) + "</div>"


def legend(items):
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="{s}"></span>{n}</span>' for n, s in items) + "</div>"


def sparkline(total, avail, short):
    W, H = 260, 64
    mx = max(max(total), max(avail)) * 1.08 or 1
    X = lambda h: 4 + h * (W - 8) / 23
    Y = lambda v: H - 4 - v / mx * (H - 8)
    pts = lambda a: " ".join(f"{X(h):.1f},{Y(v):.1f}" for h, v in enumerate(a))
    r = "".join(f'<rect x="{X(h) - 5:.1f}" y="2" width="10" height="{H - 4}" rx="2" style="fill:var(--bad);opacity:.18"/>'
                for h in range(24) if short[h] > 0)
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" height="64" preserveAspectRatio="none">{r}'
            f'<polyline fill="none" style="stroke:var(--warn)" stroke-width="1.6" stroke-dasharray="4 3" points="{pts(avail)}"/>'
            f'<polyline fill="none" style="stroke:var(--accent)" stroke-width="2.2" points="{pts(total)}"/></svg>')


# ---------------------------------------------------------------- charts (matplotlib + plot_style)
def to_html(fig, p):
    """PNG embedded in the page (no media files, so charts never go missing after a rerun)."""
    import base64
    import io
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=p["card"])
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="width:100%;display:block"/>'


def card(title, cap, body):
    """Card as in docs/design/app_mockup.html: title, caption, then chart/table/legend inside one box."""
    return f'<div class="card"><h2>{title}</h2><div class="cap">{cap}</div>{body}</div>'


def _fig(p, w=11, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    fig.patch.set_facecolor(p["card"])
    ax.set_facecolor(p["card"])
    return fig, ax


def _theme(ax, p):
    ax.title.set_color(p["text"])
    ax.xaxis.label.set_color(p["text"])
    ax.yaxis.label.set_color(p["text"])
    ax.tick_params(colors=p["muted"])
    ax.grid(True, linestyle="--", linewidth=0.6, color=p["line"], alpha=1)
    for s in ax.spines.values():
        s.set_color(p["line"])
    ax.spines[["top", "right"]].set_visible(False)


def _step(ax, y, **kw):
    """Hourly value drawn as a step across the hour."""
    x = np.r_[np.arange(24) - 0.5, 23.5]
    ax.stairs(y, x, baseline=None, **kw)


def station_chart(p, forecast, avail, after=None, band=None):
    fig, ax = _fig(p)
    h = np.arange(24)
    ymax = max(forecast.max() + (band or 0), avail.max()) * 1.15
    if band:
        ax.fill_between(h, forecast - band, forecast + band, color=p["accent"], alpha=0.18, lw=0)
    if after is None:
        ax.plot(h, forecast, color=p["accent"], lw=2.4, marker="o", ms=3)
    else:
        ax.plot(h, forecast, color=p["muted"], lw=1.6, ls="--")
        ax.plot(h, after, color=p["accent"], lw=2.4, marker="o", ms=3)
    _step(ax, avail, color=p["warn"], lw=2, ls="--")
    load = forecast if after is None else after
    for i in np.where(load > avail + 1e-9)[0]:
        ax.add_patch(plt.Rectangle((i - 0.42, 0), 0.84, ymax * 0.018, color=p["bad"], lw=0))
    ax.set_xlim(-0.6, 23.6)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(0, 24, 3))
    style(ax, None, "Hour", "MW", tick=11)
    _theme(ax, p)
    fig.tight_layout()
    return fig


def bar_pair(p, groups, base, model, ymax, step, dp=2):
    fig, ax = _fig(p, 5.6, 3.3)
    x = np.arange(len(groups))
    w = 0.34
    for dx, vals, col, name in [(-w / 2 - 0.02, base, p["base"] if "base" in p else "#64748b", "Baseline"),
                                (w / 2 + 0.02, model, p["accent"], "Model")]:
        b = ax.bar(x + dx, vals, w, color=col, label=name, zorder=3)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + ymax * 0.02, f"{v:.3f}", ha="center",
                    fontsize=11, fontweight="bold", color=p["text"])
    ax.set_xticks(x, groups)
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, step))
    style(ax, None, None, None, tick=11)
    _theme(ax, p)
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")
        t.set_color(p["text"])
    lg = ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.16))
    for t in lg.get_texts():
        t.set_color(p["muted"])
    fig.tight_layout()
    return fig


def margin_chart(p, curves, chosen, chosen_cost):
    fig, ax = _fig(p, 11, 3.4)
    cols = [p["accent"], p["muted"]]
    for (name, xs, ys), c in zip(curves, cols):
        ax.plot(xs, np.array(ys) / 1000, color=c, lw=2.2, marker="o", ms=5, label=name)
    ax.axvline(chosen, color=p["warn"], ls="--", lw=1.4)
    ax.text(chosen + 0.002, ax.get_ylim()[1] * 0.98, f"chosen {chosen:.2f} → {chosen_cost / 1000:.0f}k",
            color=p["warn"], fontweight="bold", fontsize=11, va="top")
    style(ax, None, "Safety margin", "Replay cost (k)", tick=11)
    _theme(ax, p)
    lg = ax.legend(frameon=False, fontsize=10, loc="upper right")
    for t in lg.get_texts():
        t.set_color(p["muted"])
    fig.tight_layout()
    return fig


def hbars(p, items, color):
    fig, ax = _fig(p, 5.6, 3.2)
    names = [n for n, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    ax.barh(names, vals, color=color, height=0.6, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, f"{v * 100:.1f}%", va="center", fontsize=10, color=p["muted"])
    ax.set_xlim(0, max(vals) * 1.18)
    style(ax, None, None, None, tick=10)
    _theme(ax, p)
    ax.grid(axis="y", visible=False)
    for t in ax.get_yticklabels():
        t.set_color(p["text"])
    fig.tight_layout()
    return fig
