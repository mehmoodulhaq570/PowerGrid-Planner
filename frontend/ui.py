"""Look of the Streamlit app: light/dark palettes, CSS, HTML boards and matplotlib charts.

Idea: a control-room wall panel (grey-green mosaic tiles) whose main element is a board of lit windows.
One cell = one feeder for one hour. Lit = supplied, dark = switched off by the plan.
Charts use src/plot_style.py (serif, bold labels, dashed grid).
"""
from __future__ import annotations

import base64
import html
import io

import matplotlib.pyplot as plt
import numpy as np

from plot_style import style

PALETTES = {
    "light": dict(bg="#dfe5df", card="#f5f7f3", text="#17231e", muted="#51605a", line="#c5cec5", field="#ffffff",
                  lit="#f4de9b", unlit="#2a3a35", surge="#dd7f0a", accent="#1f4f86", bus="31,79,134",
                  bad="#b3261a", risk="191,42,29", good="#2c7a4b", base="#a9b5ab", on_accent="#ffffff"),
    "dark": dict(bg="#16201d", card="#1e2a26", text="#e9efe9", muted="#a3b1a9", line="#3a4a43", field="#16201d",
                 lit="#c0a55c", unlit="#0b1110", surge="#ff8a1f", accent="#86b6e6", bus="134,182,230",
                 bad="#ff8b7d", risk="255,107,92", good="#7fcf9d", base="#5d6f67", on_accent="#10201a"),
}
LABEL, HOURS, TOTAL = 12.0, 81.6, 6.4        # column widths in %, shared by the boards and the station chart
SERIF = '"Source Serif", "Source Serif Pro", Georgia, "Times New Roman", serif'

esc = html.escape


def css(p: dict) -> str:
    """Whole-app CSS. Streamlit widgets are restyled so both themes look the same."""
    return f"""<style>
:root {{ --bg:{p['bg']}; --card:{p['card']}; --text:{p['text']}; --muted:{p['muted']}; --line:{p['line']};
  --field:{p['field']}; --lit:{p['lit']}; --unlit:{p['unlit']}; --surge:{p['surge']}; --accent:{p['accent']};
  --bus:{p['bus']}; --bad:{p['bad']}; --risk:{p['risk']}; --good:{p['good']}; }}
.stApp, [data-testid="stAppViewContainer"] {{ background:var(--bg); color:var(--text); }}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stSidebar"] {{ display:none; }}
.block-container {{ padding:1.4rem 2rem 3rem; max-width:1400px; }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div {{ color:inherit; }}

/* widgets */
.stTextInput input, [data-baseweb="input"], [data-baseweb="select"] > div {{ background:var(--field) !important;
  color:var(--text) !important; border-color:var(--line) !important; }}
[data-baseweb="select"] svg {{ fill:var(--text); color:var(--text); }}
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="popover"] li,
[data-testid="stPopoverBody"] {{ background:var(--card) !important; color:var(--text) !important; }}
[data-testid="stPopoverBody"] {{ border:1px solid var(--line) !important; }}
[data-testid="stPopoverBody"] label, [data-testid="stPopoverBody"] label p, [data-testid="stPopoverBody"] svg {{
  color:var(--text) !important; }}
[data-testid="stTooltipIcon"] svg {{ stroke:var(--muted) !important; }}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] {{
  background:rgba(var(--bus),.16) !important; }}
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button {{ background:var(--field);
  color:var(--text); border:1px solid var(--line); }}
.stButton button:hover, .stDownloadButton button:hover, [data-testid="stPopover"] button:hover {{
  border-color:var(--accent); color:var(--accent); }}
.stButton button[kind="primary"] {{ background:var(--accent); border-color:var(--accent); color:{p['on_accent']}; }}
.stButton button[kind="primary"] p {{ color:{p['on_accent']}; font-weight:600; }}
.stApp button:focus-visible, .stTextInput input:focus-visible, [data-baseweb="select"]:focus-within {{
  outline:2px solid var(--accent); outline-offset:2px; border-radius:4px; }}
[data-testid="stButtonGroup"] button {{ background:var(--field) !important; color:var(--text) !important;
  border-color:var(--line) !important; }}
[data-testid="stButtonGroup"] button[kind$="Active"] {{ background:var(--accent) !important;
  border-color:var(--accent) !important; }}
[data-testid="stButtonGroup"] button[kind$="Active"] * {{ color:{p['on_accent']} !important; font-weight:600; }}
.stTabs [data-baseweb="tab-list"] {{ gap:1.6rem; border-bottom:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ background:none; color:var(--muted); padding:.5rem 0; }}
.stTabs [data-baseweb="tab"] p {{ font-size:1rem; }}
.stTabs [data-baseweb="tab"][aria-selected="true"] {{ color:var(--text); }}
.stTabs [data-baseweb="tab"][aria-selected="true"] p {{ font-weight:600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:var(--accent); height:3px; }}
.stTabs [data-baseweb="tab-border"] {{ display:none; }}

/* text */
.brand {{ font-family:{SERIF}; font-size:1.35rem; font-weight:700; line-height:1.2; }}
.lead {{ margin:.6rem 0 1rem; max-width:62rem; }}
.lead h1 {{ font-family:{SERIF}; font-size:2.1rem; font-weight:700; line-height:1.15; margin:0 0 .35rem; padding:0;
  color:var(--text); text-wrap:balance; }}
.lead p {{ font-size:1.08rem; line-height:1.5; margin:0; max-width:75ch; }}
.facts {{ display:flex; flex-wrap:wrap; gap:.5rem 2.6rem; margin:0 0 1.1rem; }}
.facts div {{ font-size:.92rem; color:var(--muted); }}
.facts b {{ display:block; font-size:1.3rem; line-height:1.25; color:var(--text); font-variant-numeric:tabular-nums; }}
.panel {{ background:var(--card); border:1px solid var(--line); border-radius:4px; padding:1rem 1.1rem 1.1rem; margin-bottom:1rem; }}
.panel h2 {{ font-family:{SERIF}; font-size:1.2rem; font-weight:700; margin:0; padding:0; color:var(--text); }}
.panel .cap {{ font-size:.9rem; color:var(--muted); margin:.15rem 0 .8rem; max-width:80ch; }}
.warn {{ border-left:4px solid var(--bad); background:var(--card); padding:.6rem .9rem; margin:0 0 .8rem; }}
.legend {{ display:flex; flex-wrap:wrap; gap:.4rem 1.3rem; font-size:.88rem; color:var(--muted); margin-top:.8rem; }}
.sw {{ display:inline-block; width:1.05rem; height:.85rem; margin-right:.4rem; vertical-align:-.1rem; }}

/* boards: 24 equal hour columns on every row, so rows, risk blocks and the chart line up */
.scroll {{ overflow-x:auto; }}
.wide {{ min-width:820px; }}
table.board {{ border-collapse:collapse; table-layout:fixed; width:100%; font-size:.8rem; margin:0;
  font-variant-numeric:tabular-nums; color:var(--text); }}
table.board col.l {{ width:{LABEL}%; }} table.board col.h {{ width:{HOURS / 24}%; }} table.board col.t {{ width:{TOTAL}%; }}
table.board th, table.board td {{ border:1px solid var(--card); padding:0; height:19px; text-align:center; font-weight:400;
  color:var(--text); line-height:1; }}
table.board thead th {{ color:var(--muted); border-color:transparent; }}
table.board th[scope="row"] {{ text-align:left; white-space:nowrap; background:var(--card); position:sticky; left:0; z-index:1;
  padding-right:.3rem; overflow:hidden; text-overflow:ellipsis; }}
table.board th small {{ font-size:.74rem; color:var(--muted); }}
table.board td.t {{ text-align:right; color:var(--muted); }}
table.board td.on {{ background:var(--lit); }}
table.board td.off {{ background:var(--unlit); }}
table.board td.back {{ background:linear-gradient(90deg, var(--surge) 45%, var(--lit) 45%) border-box no-repeat; }}
table.board tr.station th, table.board tr.station td {{ height:21px; }}
table.board tr.space td {{ height:9px; }}
table.board tr.station th b {{ font-family:{SERIF}; font-size:1.05rem; }}
table.board td.alarm {{ box-shadow:inset 0 -4px 0 var(--bad); }}
table.board.tall td, table.board.tall tbody th {{ height:27px; }}
table.board td.flag {{ box-shadow:inset 0 0 0 2px var(--bad); font-weight:700; }}
table.board tr.gap td, table.board tr.gap th {{ height:34px; vertical-align:bottom; text-align:left; font-weight:600;
  font-size:.9rem; padding-bottom:5px; overflow:visible; }}
.stApp .chart img {{ width:100%; max-width:none; margin:0; padding:0; display:block; object-fit:fill !important; }}

table.list {{ border-collapse:collapse; width:100%; font-size:.92rem; color:var(--text); font-variant-numeric:tabular-nums; margin:0 0 1rem; }}
table.list th, table.list td {{ border:0; border-bottom:1px solid var(--line); padding:.38rem .5rem .38rem 0; text-align:right; }}
table.list th {{ color:var(--muted); font-weight:400; font-size:.86rem; }}
table.list th.x, table.list td.x {{ text-align:left; }}
table.list b.hot {{ color:var(--bad); }}
.start {{ padding:3.5rem 0 .5rem; max-width:44rem; }}
.start h1 {{ font-family:{SERIF}; font-size:2.6rem; line-height:1.1; margin:0 0 .8rem; padding:0; color:var(--text); text-wrap:balance; }}
.start p {{ font-size:1.1rem; line-height:1.55; }}
@media (max-width:700px) {{ .block-container {{ padding:1rem .9rem 2rem; }} .lead h1 {{ font-size:1.6rem; }}
  .start {{ padding-top:1.5rem; }} .start h1 {{ font-size:1.9rem; }} .panel {{ padding:.8rem; }}
  .stTabs [data-baseweb="tab-list"] {{ gap:1.1rem; }} }}
</style>"""


# ---------------------------------------------------------------- small HTML pieces
def lead(title, text):
    return f'<div class="lead"><h1>{title}</h1><p>{text}</p></div>'


def facts(items):
    """Plain figures in a row: (value, what it is)."""
    return '<div class="facts">' + "".join(f"<div><b>{v}</b>{k}</div>" for v, k in items) + "</div>"


def panel(title, cap, body):
    return f'<div class="panel"><h2>{title}</h2><div class="cap">{cap}</div>{body}</div>'


def legend(items):
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="{s}"></span>{n}</span>' for n, s in items) + "</div>"


BOARD_LEGEND = [("Supplied", "background:var(--lit)"), ("Switched off", "background:var(--unlit)"),
                ("First hour back, draws extra", "background:linear-gradient(90deg,var(--surge) 45%,var(--lit) 45%)")]


def table(head, rows, left=1):
    """head: column names, rows: lists of ready HTML. The first `left` columns are left aligned."""
    c = lambda i: ' class="x"' if i < left else ""
    return ('<table class="list"><tr>' + "".join(f"<th{c(i)}>{h}</th>" for i, h in enumerate(head)) + "</tr>"
            + "".join("<tr>" + "".join(f"<td{c(i)}>{v}</td>" for i, v in enumerate(r)) + "</tr>" for r in rows) + "</table>")


# ---------------------------------------------------------------- boards
_COLS = '<colgroup><col class="l">' + '<col class="h">' * 24 + '<col class="t"></colgroup>'


def hour_head(total=""):
    return ('<thead><tr><th scope="col" style="text-align:left">Hour</th>'
            + "".join(f'<th scope="col">{h:02d}</th>' for h in range(24)) + f'<th scope="col" style="text-align:right">{total}</th></tr></thead>')


def board(rows, total="", tall=False):
    return f'<table class="board{" tall" if tall else ""}">{_COLS}{hour_head(total)}<tbody>{rows}</tbody></table>'


def feeder_row(fid, note, shed, demand, total):
    """One feeder: lit, dark or just back, with MW on hover and the off hours spelled out for screen readers."""
    off = [h for h in range(24) if shed[h]]
    label = f"{fid}, off at " + ", ".join(f"{h:02d}" for h in off) if off else f"{fid}, supplied all day"
    cells = ""
    for h in range(24):
        cls, what = ("off", "switched off") if shed[h] else ("back", "first hour back") if h and shed[h - 1] else ("on", "supplied")
        cells += f'<td class="{cls}" title="{fid}, {h:02d}:00, {what}, demand {demand[h]:.1f} MW"></td>'
    return f'<tr aria-label="{label}"><th scope="row">{fid} <small>{note}</small></th>{cells}<td class="t">{total}</td></tr>'


def station_row(gs, short, p_over, alarm):
    cells = ""
    for h in range(24):
        s, q = short[h], None if p_over is None else p_over[h]
        tip = f"{gs}, {h:02d}:00, " + (f"{s:.1f} MW short before the plan" if s > 0 else "enough power")
        tip += "" if q is None else f", {q * 100:.0f}% chance of overload after the plan"
        bg = f"background:rgba(var(--bus),{0.10 + 0.32 * min(s / 12, 1):.2f})" if s > 0 else ""
        cells += (f'<td class="{"alarm" if q is not None and q >= alarm else ""}" style="{bg}" title="{tip}">'
                  f'{f"{s:.0f}" if s >= 0.5 else ""}</td>')
    return f'<tr class="space"><td colspan="26"></td></tr><tr class="station"><th scope="row"><b>{gs}</b> <small>MW short</small></th>{cells}<td class="t"></td></tr>'


def heading_row(text):
    return f'<tr class="gap"><th scope="row" colspan="26" style="position:static">{text}</th></tr>'


def chance_row(p_over, alarm):
    cells = ""
    for h, q in enumerate(p_over):
        cells += (f'<td class="{"flag" if q >= alarm else ""}" style="background:rgba(var(--risk),{min(q / 0.5, 1) * 0.5:.2f})"'
                  f' title="{h:02d}:00, {q * 100:.0f}% chance">{f"{q * 100:.0f}" if q >= 0.01 else ""}</td>')
    return f'<tr><th scope="row">Chance, %</th>{cells}<td class="t"></td></tr>'


def risk_row(fid, probs, th):
    cells = "".join(
        f'<td colspan="6" class="{"flag" if q >= th else ""}" style="background:rgba(var(--risk),{min(q / 0.5, 1) * 0.5:.2f})">'
        f"{q * 100:.0f}%</td>" for q in probs)
    return f'<tr><th scope="row">{fid}</th>{cells}<td class="t"></td></tr>'


# ---------------------------------------------------------------- charts (matplotlib + plot_style)
def to_html(fig, exact=False):
    """SVG inside the page: sharp at any size, no media files. exact=True keeps the axes where they were
    placed (no tight crop), so the chart lines up with a board."""
    buf = io.BytesIO()
    with plt.rc_context({"savefig.bbox": None if exact else "tight"}):
        fig.savefig(buf, format="svg", transparent=True)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<div class="chart"><img alt="" src="data:image/svg+xml;base64,{b64}"/></div>'


def _fig(p, w=11, h=3.6):
    return plt.subplots(figsize=(w, h))


def _theme(ax, p):
    ax.set_facecolor("none")
    ax.title.set_color(p["text"])
    ax.xaxis.label.set_color(p["text"])
    ax.yaxis.label.set_color(p["text"])
    ax.tick_params(colors=p["muted"])
    ax.grid(True, linestyle="--", linewidth=0.6, color=p["line"], alpha=1)
    for s in ax.spines.values():
        s.set_color(p["line"])
    ax.spines[["top", "right"]].set_visible(False)


def station_chart(p, demand, avail, after, lo=None, hi=None):
    """Demand, supply and load after the plan. Hour columns match the board below it."""
    fig = plt.figure(figsize=(11.5, 3.5))
    ax = fig.add_axes([LABEL / 100, 0.04, HOURS / 100, 0.93])
    h = np.arange(24)
    ymax = np.nanmax([demand.max() if hi is None else hi.max(), np.nanmax(avail)]) * 1.08
    if lo is not None:
        ax.fill_between(h, lo, hi, color=p["accent"], alpha=0.16, lw=0)
    ax.plot(h, demand, color=p["accent"], lw=1.6, ls="--")
    ax.plot(h, after, color=p["accent"], lw=2.8, marker="o", ms=4)
    ax.stairs(avail, np.arange(25) - 0.5, baseline=None, color=p["surge"], lw=2.4)
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(24), [""] * 24)
    style(ax, None, None, "MW", tick=11)
    _theme(ax, p)
    ax.tick_params(axis="x", length=0)
    return fig


def bar_pair(p, groups, base, model, ymax, step, dp=2):
    fig, ax = _fig(p, 5.6, 3.3)
    x = np.arange(len(groups))
    w = 0.34
    for dx, vals, col, name in [(-w / 2 - 0.02, base, p["base"], "Baseline"),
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


def margin_chart(p, curves, final=None):
    """Cost of the simple planner at each fixed margin, and of the planner in use (final) as a line."""
    fig, ax = _fig(p, 11, 3.4)
    for (name, xs, ys), c, ls in zip(curves, [p["accent"], p["muted"]], ["-", "--"]):
        ax.plot(xs, np.array(ys) / 1000, color=c, lw=2.2, ls=ls, marker="o", ms=5, label=name)
    if final:
        ax.axhline(final / 1000, color=p["surge"], lw=2.6, label="Planner in use, no fixed margin")
    style(ax, None, "Fixed safety margin", "Cost (thousand)", tick=11)
    _theme(ax, p)
    lg = ax.legend(frameon=False, fontsize=11, loc="upper center")
    for t in lg.get_texts():
        t.set_color(p["text"])
    fig.tight_layout()
    return fig


def hbars(p, items, color, fmt="{:.1%}", size=(5.6, 3.2)):
    fig, ax = _fig(p, *size)
    names = [n for n, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    ax.barh(names, vals, color=color, height=0.6, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, fmt.format(v), va="center", fontsize=10, color=p["muted"])
    ax.set_xlim(0, max(vals) * 1.18)
    style(ax, None, None, None, tick=10)
    _theme(ax, p)
    ax.grid(axis="y", visible=False)
    for t in ax.get_yticklabels():
        t.set_color(p["text"])
    fig.tight_layout()
    return fig
