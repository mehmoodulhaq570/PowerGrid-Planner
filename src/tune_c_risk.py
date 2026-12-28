"""Task C: validate the risk-aware planner against the current greedy planner (margin 0.08, spread 2.0).

Same 920 validation station-days as src/tune_c.py (same truth, out-of-fold forecast, supply profiles).
Error scenarios for a day come only from days more than 7 days away (no peeking at that day's error).
Also saves the error pool for the real test: models/task_c_resid.parquet.

Error scale (scenario errors x scale), total validation cost, no local search (greedy 267,163):
  1.0 -> 260,398 / 1.3 -> 259,081 / 1.6 -> 261,201. All better on both folds; 1.3 chosen.
Local search at 1.3 gave 256,101 on validation but was not checked on the backtest, so it is off.

Run: python src/tune_c_risk.py [S] [--no-local] [--scale=1.3] [--save]
Submitted setting: python src/tune_c_risk.py 40 --no-local --scale=1.3 --save
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_c  # noqa: E402
from features import FEAT, FOLDS, PROC, RETRAIN as MODELS  # noqa: E402
from planner import plan_station  # noqa: E402
from planner_risk import ResidPool, plan_station_risk  # noqa: E402
from replay import replay_station  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
S = int(args[0]) if args else 40
LOCAL = "--no-local" not in sys.argv
SCALE = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--scale=")), 1.0))


def main():
    t0 = time.time()
    feeders = pd.read_parquet(PROC / "feeders.parquet")
    cal = pd.read_parquet(PROC / "calendar.parquet")
    st = tune_c.test_ratios(feeders, cal)
    profiles = {gs: [g.sort_values("hour")["r"].values for _, g in d.groupby("window_id")]
                for gs, d in st.groupby("grid_station")}
    tr = tune_c.truth_table(feeders)
    oof = pd.read_parquet(FEAT / "train_b_oof.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet", columns=["date", "feeder_id", "hour", "med7"])
    v = oof.merge(fb, on=["date", "feeder_id", "hour"]).merge(tr, on=["date", "feeder_id", "hour"], how="left")
    v["pred"] = v["pred_oof"].fillna(v["med7"])
    v = v[~((v["feeder_id"] == "F40") & (v["date"] < "2026-02-01"))]

    # error pool: out-of-fold forecast errors on every training day with a real truth value
    pool_df = v[v["pred_oof"].notna() & v["truth"].notna()].assign(resid=lambda x: x["truth"] - x["pred_oof"])
    pool_df = pool_df[["date", "feeder_id", "hour", "resid"]].astype({"resid": "float32"})
    MODELS.mkdir(parents=True, exist_ok=True)
    pool_df.to_parquet(MODELS / "task_c_resid.parquet", index=False)
    pool = ResidPool(pool_df)
    print(f"error pool: {len(pool_df)} rows, {pool_df['date'].nunique()} days  ({time.time() - t0:.0f}s)", flush=True)

    # validation cases, built exactly like tune_c.main (same rng draws -> same supply profiles)
    v["truth"] = v["truth"].fillna(v["pred"])
    v = v.merge(feeders[["feeder_id", "grid_station", "priority_weight", "critical"]], on="feeder_id")
    in_fold = np.zeros(len(v), bool)
    for _, ((a, b), _) in FOLDS.items():
        in_fold |= v["date"].between(a, b).values
    v = v[in_fold & v["pred"].notna()]
    rng = np.random.default_rng(42)
    cases = []
    for (d, gs), g in v.groupby(["date", "grid_station"]):
        g = g.sort_values(["feeder_id", "hour"])
        fl = g["feeder_id"].unique()
        if len(g) != len(fl) * 24:
            continue
        P = g["pred"].values.reshape(len(fl), 24)
        T = g["truth"].values.reshape(len(fl), 24)
        fw = g.groupby("feeder_id")[["priority_weight", "critical"]].first().loc[fl]
        prof = profiles[gs][rng.integers(len(profiles[gs]))]
        cases.append(dict(date=d, gs=gs, fl=list(fl), fold="A" if d < pd.Timestamp("2026-01-01") else "B",
                          P=P, T=T, A=P.sum(0) * prof, w=fw["priority_weight"].values.astype(float),
                          c=fw["critical"].values.astype(int)))
    print(f"validation station-days: {len(cases)}", flush=True)

    srng = np.random.default_rng(7)
    rows = []
    for i, c in enumerate(cases):
        cur = replay_station(c["T"], plan_station(c["P"], c["A"], c["w"], c["c"], 0.08, 2.0), c["A"], c["w"], c["c"])
        R = pool.sample(c["fl"], S, srng, exclude=c["date"]) * SCALE
        s, _ = plan_station_risk(c["P"], c["A"], c["w"], c["c"], R, local_search=LOCAL)
        new = replay_station(c["T"], s, c["A"], c["w"], c["c"])
        rows.append(dict(fold=c["fold"], date=c["date"], gs=c["gs"], current=cur, risk=new))
        if i % 100 == 0:
            r = pd.DataFrame(rows)
            print(f"  {i}: current {r.current.sum():.0f}  risk {r.risk.sum():.0f}  ({time.time() - t0:.0f}s)", flush=True)
    r = pd.DataFrame(rows)
    tab = r.groupby("fold")[["current", "risk"]].sum()
    tab.loc["total"] = tab.sum()
    tab["change_%"] = (tab["risk"] / tab["current"] - 1) * 100
    print("\n" + tab.round(1).to_string())
    print(f"station-days better / worse / same: {(r.risk < r.current - 1e-6).sum()} / "
          f"{(r.risk > r.current + 1e-6).sum()} / {(abs(r.risk - r.current) <= 1e-6).sum()}")
    wins = all(tab.loc[f, "risk"] < tab.loc[f, "current"] for f in ["A", "B"])
    print("WINS on both folds:", wins, f"({time.time() - t0:.0f}s)")
    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    r.to_csv(out / f"tune_c_risk_S{S}{'' if LOCAL else '_nolocal'}{'' if SCALE == 1 else f'_x{SCALE}'}.csv", index=False)
    json.dump(dict(S=S, local=LOCAL, wins=bool(wins), cost=tab.to_dict()),
              open(out / f"tune_c_risk_S{S}{'' if LOCAL else '_nolocal'}{'' if SCALE == 1 else f'_x{SCALE}'}.json", "w"), indent=2, default=float)
    if "--save" in sys.argv:
        save_config(wins, tab)


def save_config(wins, tab):
    """Switch models/task_c.json to the risk planner (only if it beat the greedy planner on both folds).
    The greedy margin and spread stay in the file as the fallback."""
    p = MODELS / "task_c.json"
    c = json.loads(p.read_text())
    if not wins:
        print("not saved: risk planner did not win on both folds")
        return
    c.update(planner="risk", scenarios=S, seed=0, local_search=LOCAL, resid_scale=SCALE,
             risk_validation=dict(cost=float(tab.loc["total", "risk"]), greedy_cost=float(tab.loc["total", "current"]),
                                  note="src/tune_c_risk.py, 920 station-days, better on both folds"))
    p.write_text(json.dumps(c, indent=2))
    print(f"saved {p}: planner risk, S {S}, scale {SCALE}, local search {LOCAL}")


if __name__ == "__main__":
    main()
