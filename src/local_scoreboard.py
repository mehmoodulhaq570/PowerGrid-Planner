"""Local scoreboard: turn backtest metrics into leaderboard-style points.

The PDF does not give the points formula. We know the real points for Submission #1 on the 5 public
windows, so we try likely formulas on the Submission #1 backtest and keep the ones that land closest.
Then the same formulas score other versions (e.g. Submission #2) on the same backtest cases.

Use only to COMPARE VERSIONS on our own cases, never to tune against the real scoreboard.
Run: python src/local_scoreboard.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "backtest" / "results"
PUBLIC_SUB1 = {"A": 11.56, "B": 13.30, "C": 22.62}       # real scoreboard, Submission #1
TOP_TEAM = {"A": 12.25, "B": 13.50, "C": 23.03}

FORMULAS = {
    "A": {
        "15 x AUC": lambda r: 15 * r["A_auc"],
        "20 x mean(AUC, F1)": lambda r: 20 * (r["A_auc"] + r["A_f1"]) / 2,
        "10 x AUC + 10 x F1": lambda r: 10 * r["A_auc"] + 10 * r["A_f1"],
        "15 x (0.7 AUC + 0.3 F1)": lambda r: 15 * (0.7 * r["A_auc"] + 0.3 * r["A_f1"]),
        "20 x (0.7 AUC + 0.3 F1)": lambda r: 20 * (0.7 * r["A_auc"] + 0.3 * r["A_f1"]),
    },
    "B": {
        "15 x R2": lambda r: 15 * r["B_r2_all"],
        "15 / (1 + RMSE)": lambda r: 15 / (1 + r["B_rmse_all"]),
        "15 x (1 - RMSE / 3.2)": lambda r: 15 * (1 - r["B_rmse_all"] / 3.2),
    },
    "C": {
        "30 x saving vs shed-nothing": lambda r: 30 * r["C_saving_vs_no_shed"],
        "25 x share of possible saving": lambda r: 25 * (r["C_cost_no_shed"] - r["C_cost"]) /
                                                   (r["C_cost_no_shed"] - r["C_cost_perfect_forecast"]),
        "25 x saving vs shed-nothing": lambda r: 25 * r["C_saving_vs_no_shed"],
        "30 x share of possible saving": lambda r: 30 * (r["C_cost_no_shed"] - r["C_cost"]) /
                                                   (r["C_cost_no_shed"] - r["C_cost_perfect_forecast"]),
    },
}


def load(tag):
    p = BT / f"backtest_results{tag}.csv"
    t = pd.read_csv(p, index_col=0)
    return t.drop(index=["mean", "std"], errors="ignore")


def main():
    # "" = current models (Submission #3 candidate); "_sub2" = saved Submission #2 backtest, if present
    v1, v2 = load("_v1"), load("")
    v_sub2 = load("_sub2") if (BT / "backtest_results_sub2.csv").exists() else None
    print("Formulas scored on the Submission #1 backtest (mean of 4 cases) vs the real public points:\n")
    best = {}
    for task, fs in FORMULAS.items():
        rows = []
        for name, f in fs.items():
            pts1 = v1.apply(f, axis=1)
            rows.append((name, pts1.mean(), pts1.mean() - PUBLIC_SUB1[task]))
        rows.sort(key=lambda x: abs(x[2]))
        best[task] = rows[0][0]
        print(f"Task {task} (real: {PUBLIC_SUB1[task]})")
        for name, p, d in rows:
            print(f"   {name:32s} {p:6.2f}   off by {d:+.2f}")
    print("\nLocal scoreboard with the closest formula per task (mean over 4 cases, +- std):\n")
    out = []
    for task in "ABC":
        f = FORMULAS[task][best[task]]
        p1, p2 = v1.apply(f, axis=1), v2.apply(f, axis=1)
        row = dict(task=task, formula=best[task], sub1=f"{p1.mean():.2f} +- {p1.std():.2f}")
        if v_sub2 is not None:
            ps2 = v_sub2.apply(f, axis=1)
            row.update(sub2=f"{ps2.mean():.2f}", current=f"{p2.mean():.2f} +- {p2.std():.2f}",
                       change_vs_sub2=round(p2.mean() - ps2.mean(), 3),
                       cases_better_vs_sub2=f"{int((p2 > ps2).sum())}/{len(p2)}")
        else:
            row.update(sub2=f"{p2.mean():.2f} +- {p2.std():.2f}")
        row.update(change_vs_sub1=round(p2.mean() - p1.mean(), 2), real_sub1=PUBLIC_SUB1[task],
                   top_team=TOP_TEAM[task])
        out.append(row)
    t = pd.DataFrame(out).set_index("task")
    print(t.to_string())
    t.to_csv(BT / "local_scoreboard.csv")
    print("\nsaved backtest/results/local_scoreboard.csv")


if __name__ == "__main__":
    main()
