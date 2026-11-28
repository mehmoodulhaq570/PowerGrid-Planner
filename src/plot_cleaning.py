"""Before/after plots for dataset/DATA_CLEANING.md.  Run: python src/plot_cleaning.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_style import (LEGEND, C_ACTUAL, C_BLUE, C_GRAY, C_GREEN, C_ORANGE, C_PRED, C_PURPLE,  # noqa: E402
                        C_RED, plt, save, style)

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "dataset" / "processed"
OUT = P / "plots"
m = pd.read_parquet(P / "train" / "meter.parquet")

# 1. kW fix: F04 raw vs cleaned (daily mean)
d = m[m.feeder_id == "F04"].set_index("ts")
fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))
axes[0].plot(d["load"].resample("D").mean(), lw=2, color=C_PRED, label="Raw meter value")
axes[0].legend(fontsize=LEGEND, loc="upper right")
style(axes[0], "(a) F04 Raw Reading - kW until Nov 2025, then MW", "Date", "Raw value (daily mean)")
axes[1].plot(d["load_clean"].resample("D").mean(), lw=2, color=C_BLUE, label="Cleaned load (MW)")
axes[1].legend(fontsize=LEGEND, loc="upper right")
style(axes[1], "(b) F04 After Cleaning", "Date", "Load (MW, daily mean)")
save(fig, OUT, "01_kw_fix_F04")

# 2. One week of one feeder: every hour labelled by status
d = m[(m.feeder_id == "F30") & (m.ts >= "2025-07-07") & (m.ts < "2025-07-14")]
fig, ax = plt.subplots(figsize=(20, 6.5))
ax.plot(d.ts, d.load_mw, color=C_GRAY, lw=1.2, alpha=0.6, label="Raw reading")
colors = {"ok": C_BLUE, "off": "black", "partial": C_ORANGE, "pickup": C_RED,
          "stuck": C_PURPLE, "missing": C_GREEN}
for s, c in colors.items():
    x = d[d.status == s]
    if len(x):
        ax.plot(x.ts, x.load_mw.fillna(0), "o", ms=6, color=c, label=s)
ax.legend(fontsize=LEGEND, loc="upper left", ncol=6)
style(ax, "F30, One Week in July 2025 - Hour Status (only 'ok' hours are used as demand)",
      "Date", "Load (MW)")
save(fig, OUT, "02_status_week_F30")

# 3. Rearrangement: F12, F40 and their sum (monthly mean of non-zero readings)
x = m[m.feeder_id.isin(["F12", "F40"])].copy()
x["month"] = x.ts.dt.to_period("M").dt.to_timestamp()
mon = x.groupby(["month", "feeder_id"]).load_mw.apply(lambda s: s[s > 0].mean()).unstack()
fig, ax = plt.subplots(figsize=(20, 6.5))
ax.plot(mon.index, mon["F12"], marker="o", lw=2, color=C_BLUE, label="F12")
ax.plot(mon.index, mon["F40"], marker="o", lw=2, color=C_ORANGE, label="F40 (new, Feb 2026)")
ax.plot(mon.index, mon["F12"] + mon["F40"].fillna(0), marker="s", lw=2, ls="--", color=C_GRAY,
        label="F12 + F40")
ax.axvline(pd.Timestamp("2026-02-01"), color="black", ls="--", lw=1.5)
ax.legend(fontsize=LEGEND, loc="upper right")
style(ax, "F12 Split in Feb 2026 - Part of its Load Moved to F40", "Month", "Load (MW, monthly mean)")
save(fig, OUT, "03_rearrangement_F12_F40")

# 4. Pick-up: load in first hour back vs normal, by hours off
# baseline = same feeder, same hour, median of the surrounding +-3 days (fair for seasonal level)
piv = m.pivot_table(index=["feeder_id", "hour"], columns="date", values="load_clean")
med = piv.T.rolling(7, center=True, min_periods=3).median().T.stack().rename("med").reset_index()
s = m.merge(med, on=["feeder_id", "hour", "date"], how="left")
p = s[(s.status == "pickup") & (s.off_min == 0)]
r = (p.load_mw / p.med).groupby(p.k_before.clip(upper=3)).median()
fig, ax = plt.subplots(figsize=(10, 6.5))
xs = [str(k) for k in r.index]
ax.bar(xs, r.values, color=C_ACTUAL, edgecolor="black", lw=0.6, label="Measured in data")
ax.plot(["1", "2", "3"], [1.12, 1.24, 1.36], "o--", color=C_PRED, lw=2, ms=8, label="Replay rule 3")
for xi, v in zip(xs, r.values):
    ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=12, fontweight="bold")
ax.axhline(1, color="black", lw=0.8)
ax.set_ylim(0.9, 1.5)
ax.legend(fontsize=LEGEND, loc="upper left")
style(ax, "Pick-up in First Hour Back", "Hours off before (k, capped at 3)", "Load / normal load")
save(fig, OUT, "04_pickup")
print("pick-up ratios:", r.round(3).to_dict())
