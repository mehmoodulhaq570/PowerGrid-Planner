"""Score submission CSVs against hidden answers (like the organizers do).

  A: ROC-AUC on trip_prob, F1 on trip_flag (+ precision, recall)
  B: RMSE and R2 on demand_mw (all hours, and measured hours only)
  C: replay cost with the 6 rules against the true demand, next to two references:
     shed nothing, and our planner with a perfect forecast.

Run: python src/evaluate.py <case_folder> [<submission_folder>]
     case_folder has test/ and answers/ (made by src/make_backtest.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from planner import plan_all  # noqa: E402
from replay import replay_all  # noqa: E402


def score(case: Path, sub: Path) -> dict:
    case, sub = Path(case), Path(sub)
    test, ans = case / "test", case / "answers"
    out = {}

    a = pd.read_csv(sub / "submission_a.csv").merge(pd.read_csv(ans / "answer_a.csv"), on="row_id")
    a = a[a["trip"].notna()]
    tp = int(((a.trip_flag == 1) & (a.trip == 1)).sum())
    out["A_auc"] = float(roc_auc_score(a["trip"], a["trip_prob"]))
    out["A_f1"] = float(f1_score(a["trip"], a["trip_flag"]))
    out["A_precision"] = tp / max(int(a.trip_flag.sum()), 1)
    out["A_recall"] = tp / max(int(a.trip.sum()), 1)
    out["A_trip_rate"] = float(a["trip"].mean())

    b = pd.read_csv(sub / "submission_b.csv").merge(pd.read_csv(ans / "answer_b.csv"), on="row_id")
    rows = pd.read_csv(test / "task_b_rows.csv")
    b = b.merge(rows, on="row_id")
    exists = b["demand"].notna() & ~((b["demand"] == 0) & (b["measured"] == 0))
    for tag, msk in [("all", exists), ("measured", exists & (b["measured"] == 1))]:
        e = b.loc[msk, "demand_mw"] - b.loc[msk, "demand"]
        y = b.loc[msk, "demand"]
        out[f"B_rmse_{tag}"] = float(np.sqrt((e ** 2).mean()))
        out[f"B_r2_{tag}"] = float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())

    c = pd.read_csv(sub / "submission_c.csv").merge(b[["row_id", "window_id", "feeder_id", "date", "hour",
                                                         "demand", "demand_mw"]], on="row_id")
    feeders = pd.read_csv(case / "feeders.csv")
    c = c.merge(feeders[["feeder_id", "grid_station", "priority_weight", "critical"]], on="feeder_id")
    c = c.merge(pd.read_csv(test / "station_supply.csv"), on=["window_id", "grid_station", "date", "hour"])
    c["demand_true"] = c["demand"].fillna(c["demand_mw"])
    out["C_cost"], _ = replay_all(c, "shed", "demand_true")
    out["C_cost_no_shed"], _ = replay_all(c.assign(none=0), "none", "demand_true")
    perfect = plan_all(c.drop(columns="shed"), margin=0.0, pred_col="demand_true")
    out["C_cost_perfect_forecast"], _ = replay_all(perfect, "shed", "demand_true")
    out["C_saving_vs_no_shed"] = 1 - out["C_cost"] / out["C_cost_no_shed"]
    return out


def main():
    case = Path(sys.argv[1])
    sub = Path(sys.argv[2]) if len(sys.argv) > 2 else case / "submission"
    print(json.dumps(score(case, sub), indent=2))


if __name__ == "__main__":
    main()
