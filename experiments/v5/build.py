"""Version 5 = best of the three trees: formula demand model (B), hazard model (A), planner (C).

    python experiments/v5/build.py final        -> experiments/v5/models/          (trained on all days)
    python experiments/v5/build.py heldout      -> experiments/v5/heldout/<period>/ (never saw the backtest period)
    python experiments/v5/build.py backtest     4 cases, same scoring as src/backtest.py -> experiments/v5/backtest.csv

Needs experiments/b_boost/{models,heldout,train_b_oof.parquet} (train_b2.py). models/ (Submission #4) is only read.
"""
from __future__ import annotations

import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "a_next"), str(ROOT / "experiments" / "b_boost")]
import predict  # noqa: E402
from features import FOLDS  # noqa: E402

BB = ROOT / "experiments" / "b_boost"
OOF = BB / "train_b_oof.parquet"
PERIODS = {"JulOct2025": ("2025-06-23", "2025-11-08"), "MayJun2026": ("2026-04-23", "2026-12-31")}
CASES = {"case1_JulOct25": "JulOct2025", "case2_JulOct25": "JulOct2025",
         "case3_MayJun26": "MayJun2026", "case4_MayJun26": "MayJun2026"}
PLAN = json.loads((HERE / "planner.json").read_text())        # planner settings, chosen in experiments/c_next


def outside(d, period):
    if period is None:
        return np.ones(len(d), bool)
    lo, hi = map(pd.Timestamp, PERIODS[period])
    return ((d < lo) | (d > hi)).values


def error_pool() -> pd.DataFrame:
    """Out-of-fold forecast errors against the rebuilt demand, one row per feeder-hour with a usable reading."""
    o = pd.read_parquet(OOF)
    o["resid"] = (o["y_full"] - o["pred_oof"]).astype("float32")
    return o.loc[o["resid"].notna(), ["date", "feeder_id", "hour", "resid"]]


def fold_scores() -> dict:
    """Held-out Task B models on their fold: RMSE and R2 on the same target as Submission #4."""
    from features_b2 import features, repair, train_windows
    from features import fold_masks
    from predict_b2 import apply_model, load
    from train_b2 import FOLD_PERIOD, data
    D, cv = data(), {}
    for f, per in FOLD_PERIOD.items():
        B = load(BB / "heldout" / f"models_{per}")
        lo = pd.Timestamp(FOLDS[f][0][0]) - pd.Timedelta(days=60)          # enough past for the outage search
        m, w = (D[k][(D[k]["ts"] >= lo) & (D[k]["ts"] < pd.Timestamp(FOLDS[f][0][1]) + pd.Timedelta(days=1))] for k in ["meter", "weather"])
        fb = features(train_windows(repair(m, w, D["cal"], D["feeders"], B["M"]), w, D["cal"], D["feeders"]), B["M"], D["feeders"])
        v = fb.assign(p=apply_model(fb, B))[fold_masks(fb["date"])[f][1]].dropna(subset=["y", "p"])
        e = v["y"] - v["p"]
        cv[f"final|{f}"] = dict(rmse=float((e ** 2).mean() ** 0.5), r2=float(1 - (e ** 2).sum() / ((v["y"] - v["y"].mean()) ** 2).sum()))
    return cv


def assemble(out: Path, period=None, threshold=None) -> dict:
    import task_a_next as T
    out.mkdir(parents=True, exist_ok=True)
    src = BB / ("models" if period is None else f"heldout/models_{period}")
    for f in ["normal_model.npz", "correction.npz", "meta.json"]:
        shutil.copy(src / f, out / f)
    shutil.copy((ROOT / "models" if period is None else ROOT / "backtest" / f"models_{period}") / "feeder_profile.parquet", out)
    for f in ["feeders.csv", "calendar.csv"]:
        shutil.copy(ROOT / "models" / f, out / f)
    a = T.train(OOF, exclude=period and PERIODS[period], out=out, threshold=threshold)
    pool = error_pool()
    pool[outside(pool["date"], period)].to_parquet(out / "task_c_resid.parquet", index=False)
    (out / "task_c.json").write_text(json.dumps(PLAN, indent=2))
    (out / "task_a_meta.json").write_text(json.dumps(dict(chosen="hazard", threshold=a["threshold"], prior=0.05), indent=2))
    (out / "task_b_meta.json").write_text(json.dumps(dict(kind="formula"), indent=2))
    return a


def final():
    out = HERE / "models"
    a = assemble(out)
    old = json.loads((ROOT / "models" / "task_b_meta.json").read_text())
    (out / "task_a_meta.json").write_text(json.dumps(dict(
        chosen="hazard", kind="hazard", threshold=a["threshold"], prior=0.05, pooled_f1=a["pooled_f1"],
        cv={f"hazard|{f}": dict(auc=v["auc"]) for f, v in a["cv"].items()},
        metrics_at_threshold={f: dict(f1=v["f1"]) for f, v in a["cv"].items()}), indent=2))
    (out / "task_b_meta.json").write_text(json.dumps(dict(
        kind="formula", cv=fold_scores(), baseline_lag7=old["baseline_lag7"],
        steps=[["Same hour last week", 0.725, 0.968], ["Submission #4", 0.341, 0.431],
               ["Submission #4, history rebuilt", 0.334, 0.419], ["Demand formula", 0.308, 0.370],
               ["Formula and last-hours error", 0.307, 0.369], ["Final, with correction trees", 0.307, 0.367]]), indent=2))
    print("cut-off", a["threshold"], a["cv"], json.loads((out / "task_b_meta.json").read_text())["cv"])


def heldout():
    th = json.loads((HERE / "models" / "task_a_hazard.json").read_text())["threshold"]
    for p in PERIODS:
        assemble(HERE / "heldout" / p, p, th)
        print("held-out models", p, flush=True)


def one(case):
    from evaluate import score
    c, sub = ROOT / "backtest" / case, HERE / "backtest" / case
    predict.run(c / "test", sub, log=lambda *a: None, models_dir=HERE / "heldout" / CASES[case])
    return dict(score(c, sub), case=case)


def backtest():
    with Pool(4) as pool:
        t = pd.DataFrame(pool.map(one, CASES)).set_index("case")
    t = pd.concat([t, t.agg(["mean", "std"])])
    t.to_csv(HERE / "backtest.csv")
    old = pd.read_csv(ROOT / "backtest" / "results" / "backtest_results.csv", index_col=0)
    cols = ["A_auc", "A_f1", "B_rmse_all", "B_rmse_measured", "B_r2_all", "C_cost", "C_saving_vs_no_shed"]
    print("Submission #4\n" + old[cols].round(4).to_string() + "\n\nVersion 5\n" + t[cols].round(4).to_string())


if __name__ == "__main__":
    for step in sys.argv[1:] or ["final", "heldout", "backtest"]:
        dict(final=final, heldout=heldout, backtest=backtest)[step]()
