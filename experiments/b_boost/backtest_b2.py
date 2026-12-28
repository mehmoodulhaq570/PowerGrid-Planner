"""Score the held-out boosted models on the 4 backtest cases, next to the current model (Submission #4 pipeline).

Same numbers as src/evaluate.py (B part), plus `clean` = measured hours without pick-up or half-hour outages in them,
and `rebuilt` = every hour with a usable reading, demand rebuilt with the exact pick-up rule (closest to the real test).
Run: python experiments/b_boost/backtest_b2.py        (needs heldout/ models from train_b2.py --folds)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from clean import clean_folder  # noqa: E402
from features_b2 import repair  # noqa: E402
from normal_model import NormalModel  # noqa: E402
from predict_b2 import predict_b2  # noqa: E402
from train_b2 import data  # noqa: E402

CASES = {"case1_JulOct25": "JulOct2025", "case2_JulOct25": "JulOct2025", "case3_MayJun26": "MayJun2026", "case4_MayJun26": "MayJun2026"}


def score(b, pred):
    y = b["demand"]
    out = {}
    exists = y.notna() & ~((y == 0) & (b["measured"] == 0))
    for tag, k in [("all", exists), ("measured", exists & (b["measured"] == 1)), ("clean", b["trusted"] & exists), ("rebuilt", b["demand_full"].notna())]:
        e, y = (b[pred] - b["demand_full"], b["demand_full"]) if tag == "rebuilt" else (b[pred] - b["demand"], b["demand"])
        out[f"rmse_{tag}"] = float(np.sqrt((e[k] ** 2).mean()))
        out[f"r2_{tag}"] = float(1 - (e[k] ** 2).sum() / ((y[k] - y[k].mean()) ** 2).sum())
    return out


def main():
    D, rows, tabs = data(), [], {}
    for case, per in CASES.items():
        c = ROOT / "backtest" / case
        md = HERE / "heldout" / f"models_{per}"
        if per not in tabs:
            tabs[per] = repair(D["meter"], D["weather"], D["cal"], D["feeders"], NormalModel.load(md / "normal_model.npz"))[
                ["feeder_id", "date", "hour", "trusted", "demand_full"]]
        fe, cal = pd.read_csv(c / "feeders.csv", parse_dates=["commissioned"]), pd.read_csv(c / "calendar.csv", parse_dates=["date"])
        t = time.time()
        res = clean_folder(c / "test", fe)
        b = res["task_b"].merge(pd.read_csv(c / "answers" / "answer_b.csv"), on="row_id")
        b = b.merge(pd.read_csv(c / "submission" / "submission_b.csv").rename(columns={"demand_mw": "current"}), on="row_id")
        b = b.merge(predict_b2(res, fe, cal, md).rename(columns={"demand_mw": "boost"}), on=["window_id", "feeder_id", "date", "hour"])
        sec = time.time() - t
        b = b.merge(predict_b2(res, fe, cal, md, clean_weather=False).rename(columns={"demand_mw": "boost_raw_weather"}),
                    on=["window_id", "feeder_id", "date", "hour"])
        b = b.merge(tabs[per], on=["feeder_id", "date", "hour"], how="left")
        b["trusted"] = b["trusted"].eq(True)
        for m in ["current", "boost", "boost_raw_weather"]:
            rows.append(dict(case=case, model=m, **score(b, m), seconds=round(sec, 1) if m == "boost" else np.nan))
    t = pd.DataFrame(rows)
    t = pd.concat([t, t.drop(columns="case").groupby("model").mean().reset_index().assign(case="mean")])
    print(t.set_index(["case", "model"]).round(3).to_string())
    t.to_csv(HERE / "backtest_b2.csv", index=False)


if __name__ == "__main__":
    main()
