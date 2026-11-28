"""Checks the 3 submission CSVs against the sample files and the Task C rules.
Run: python tests/check_submission.py [outputs_folder] [test_folder]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs"
test = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "dataset" / "raw" / "test"
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


for t, cols in [("a", ["row_id", "trip_prob", "trip_flag"]), ("b", ["row_id", "demand_mw"]), ("c", ["row_id", "shed"])]:
    s = pd.read_csv(out / f"submission_{t}.csv")
    ref = pd.read_csv(test / f"sample_submission_{t}.csv")
    check(list(s.columns) == cols, f"{t}: columns {list(s.columns)}")
    check(len(s) == len(ref) and (s["row_id"].values == ref["row_id"].values).all(), f"{t}: {len(s)} rows, same row_ids as sample")
    check(s.notna().all().all(), f"{t}: no empty values")

a = pd.read_csv(out / "submission_a.csv")
check(a["trip_prob"].between(0, 1).all(), "a: trip_prob in [0, 1]")
check(set(a["trip_flag"].unique()) <= {0, 1}, f"a: trip_flag 0/1, flagged {a['trip_flag'].mean():.1%}")
b = pd.read_csv(out / "submission_b.csv")
check((b["demand_mw"] >= 0).all() and b["demand_mw"].max() < 20, f"b: demand in [0, 20), mean {b['demand_mw'].mean():.2f}")

c = pd.read_csv(out / "submission_c.csv")
rows = pd.read_csv(test / "task_b_rows.csv").merge(c, on="row_id")
f = pd.read_csv(ROOT / "dataset" / "raw" / "feeders.csv")
rows = rows.merge(f[["feeder_id", "critical"]], on="feeder_id")
check(set(c["shed"].unique()) <= {0, 1}, f"c: shed 0/1, {c['shed'].sum()} feeder-hours shed")
check(rows.loc[rows.critical == 1, "shed"].sum() == 0, "c: no critical feeder shed (rule 4)")
g = rows.sort_values(["window_id", "feeder_id", "hour"]).groupby(["window_id", "feeder_id"])["shed"]
# rules 5 and 6 are charges, not bans: the planner pays them only when that is the cheapest option
over6 = (g.sum() - 6).clip(lower=0).sum()
runs = g.apply(lambda s: sum(max(len(x) - 2, 0) for x in "".join(map(str, s)).split("0")))
print(f"INFO c: hours past the 6-hour daily limit (rule 5): {over6}; hours past 2 in a row (rule 6): {runs.sum()}")
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
