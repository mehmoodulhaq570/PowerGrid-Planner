"""Backtest: our own hidden test cases, scored like the leaderboard.

For each case: cut a test-style folder from the raw training data (src/make_backtest.py),
run the full pipeline on it as a new folder (src/predict.py), score the 3 CSVs (src/evaluate.py).

Honest scores: each case uses models trained WITHOUT its period (same settings as the final models:
features, rounds, seeds, cut-off, planner). Task A uses the hour-level model when models/ has one. Final models saw all training days, so they are never
scored on training days.

This scores the competition version (Submission #4). Version 5: experiments/v5/build.py backtest.

Run: python src/backtest.py           (all cases)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, SUB4  # noqa: E402
from make_backtest import BT, make_case  # noqa: E402
import predict  # noqa: E402
from evaluate import score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = SUB4

# held-out periods: models for these cases never train on target days inside the period
PERIODS = {
    "JulOct2025": ("2025-06-23", "2025-11-08"),     # same season as the real test
    "MayJun2026": ("2026-04-23", "2026-12-31"),     # most recent, pure forward
}
CASES = {   # name: (period, first target day, step in days)  -> 10 windows each
    "case1_JulOct25": ("JulOct2025", "2025-07-03", 12),
    "case2_JulOct25": ("JulOct2025", "2025-07-09", 12),
    "case3_MayJun26": ("MayJun2026", "2026-05-02", 6),
    "case4_MayJun26": ("MayJun2026", "2026-05-05", 6),
}


def train_heldout(period: str, src: Path = MODELS, tag: str = "", oof: Path = None) -> Path:
    """Train models without the period, with the same settings as the models in `src`.
    tag="_v1" + src=submissions/sub1/models rebuilds the Submission #1 setup (single B model, single A seed, no spread)."""
    from train_b import fit as fit_b, prep, save_profile

    lo, hi = map(pd.Timestamp, PERIODS[period])
    out = BT / f"models_{period}{tag}"
    keep = lambda d: (d < lo) | (d > hi)
    df = prep(pd.read_parquet(FEAT / "train_b.parquet"))
    d = df[df["y"].notna() & df["level7"].notna() & keep(df["date"])]
    def copy_c():
        shutil.copy(src / "task_c.json", out / "task_c.json")
        if (src / "task_c_resid.parquet").exists():          # risk planner error pool, without the period
            r = pd.read_parquet(src / "task_c_resid.parquet")
            r[keep(r["date"])].to_parquet(out / "task_c_resid.parquet", index=False)

    if out.exists() and "--retrain" not in sys.argv:          # reuse held-out models from an earlier run
        save_profile(d, out)
        copy_c()
        am = json.loads((src / "task_a_meta.json").read_text())
        if am.get("hourly") and not json.loads((out / "task_a_meta.json").read_text()).get("hourly"):
            heldout_a(src, out, keep, oof)                    # earlier run had the older block model
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    bm = json.loads((src / "task_b_meta.json").read_text())
    if "members" not in bm:     # Submission #1 format: one raw model
        bm["members"] = [dict(name="raw", target=bm.get("target", "raw"), file="task_b.txt", rounds=bm["rounds"])]
    for m in bm["members"]:
        b = fit_b(d, None, bm["features"], m["target"], m["rounds"])
        b.save_model(str(out / m["file"]))
    (out / "task_b_meta.json").write_text(json.dumps(bm))
    save_profile(d, out)

    heldout_a(src, out, keep, oof)
    copy_c()
    return out


def heldout_a(src: Path, out: Path, keep, oof: Path = None) -> None:
    """Task A models without the period: hour-level if `src` has it, else the block model."""
    import lightgbm as lgb
    from train_a import SEEDS, add_rates, block_pred_features, fit as fit_a

    am = json.loads((src / "task_a_meta.json").read_text())
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet").merge(
        pd.read_parquet(oof or FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]],
        on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    da = fa[fa["y"].notna() & keep(fa["date"])]
    full = add_rates(da, da)
    spw = am["params"].get("scale_pos_weight", 1.0)
    am.setdefault("files", ["task_a.txt"])
    if am.get("hourly"):
        import train_a_hourly as ah
        hm = am["hourly"]
        h = add_rates(ah.labels(ah.hourly_frame(fb, da, fb["pred_oof"].values)), da)
        for x in hm["files"]:
            rounds = lgb.Booster(model_file=str(src / x["file"])).num_trees()
            m = lgb.train(dict(ah.HOUR_PARAMS, seed=x["seed"]), lgb.Dataset(h[hm["features"]], h[x["target"]]), rounds)
            m.save_model(str(out / x["file"]))
    for f, s in zip([] if am.get("hourly") else am["files"], SEEDS):
        fit_a(full, am["features"], rounds=am["rounds"], seed=s, spw=spw).save_model(str(out / f))
    full.groupby(["feeder_id", "block"])[["rate_f", "rate_fb"]].first().reset_index().to_parquet(
        out / "task_a_rates.parquet", index=False)
    am["prior"] = float(da["y"].mean())
    (out / "task_a_meta.json").write_text(json.dumps(am, default=float))


def main():
    t0 = time.time()
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    v1 = "--v1" in sys.argv          # Submission #1 models (for the local scoreboard)
    tag = "_v1" if v1 else ""
    src = ROOT / "submissions" / "sub1" / "models" if v1 else MODELS
    oof = ROOT / "submissions" / "sub1" / "models" / "train_b_oof.parquet" if v1 else None
    mdirs = {}
    rows = []
    for name, (period, start, step) in CASES.items():
        if only and name not in only:
            continue
        if period not in mdirs:
            print(f"training held-out models for {period} ...", flush=True)
            mdirs[period] = train_heldout(period, src, tag, oof)
        days = pd.date_range(start, periods=10, freq=f"{step}D")
        case = make_case(name, days, seed=len(rows))
        sub = case / f"submission{tag}"
        predict.run(case / "test", sub, log=lambda *a: None, models_dir=mdirs[period])
        r = score(case, sub)
        r["case"] = name
        rows.append(r)
        print(f"{name}: A auc {r['A_auc']:.3f} f1 {r['A_f1']:.3f} | B rmse {r['B_rmse_all']:.3f} "
              f"(measured {r['B_rmse_measured']:.3f}) r2 {r['B_r2_all']:.3f} | C cost {r['C_cost']:.0f} "
              f"(no-shed {r['C_cost_no_shed']:.0f}, perfect {r['C_cost_perfect_forecast']:.0f})  "
              f"({time.time() - t0:.0f}s)", flush=True)
    t = pd.DataFrame(rows).set_index("case")
    cols = ["A_auc", "A_f1", "A_precision", "A_recall", "A_trip_rate", "B_rmse_all", "B_rmse_measured",
            "B_r2_all", "C_cost", "C_cost_no_shed", "C_cost_perfect_forecast", "C_saving_vs_no_shed"]
    t = t[cols]
    summary = pd.concat([t, t.agg(["mean", "std"])])
    print("\n" + summary.round(3).to_string())
    (BT / "results").mkdir(parents=True, exist_ok=True)
    summary.to_csv(BT / "results" / f"backtest_results{tag}.csv")
    print(f"\nsaved backtest/results/backtest_results{tag}.csv  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
