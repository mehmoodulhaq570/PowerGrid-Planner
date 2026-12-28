"""The 4 backtest cases with the held-out models and the new planner. Same A and B, only the plan differs.
Writes only to the cache folder. Run: python backtest_next.py <name> [key=value ...]   (name "baseline" = submitted planner)"""
from __future__ import annotations

import ast
import json
import sys
import time

import pandas as pd

import cases as C
import predict
from evaluate import score
from planner_next import ErrorPool, plan_all_risk

BT = C.ROOT / "backtest"
CASES = {"case1_JulOct25": "JulOct2025", "case2_JulOct25": "JulOct2025",
         "case3_MayJun26": "MayJun2026", "case4_MayJun26": "MayJun2026"}


def pool_with_pred(path):
    """The saved pool has only the error; the forecast of those days comes from the out-of-fold file."""
    oof = pd.read_parquet(C.FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]]
    return pd.read_parquet(path).merge(oof.rename(columns=dict(pred_oof="pred")), on=["date", "feeder_id", "hour"], how="left")


def main():
    a = sys.argv[1:]
    name, opts = a[0], {k: ast.literal_eval(v) for k, v in (x.split("=") for x in a[1:])}
    out = {}
    for case, per in CASES.items():
        md = BT / f"models_{per}"
        base = C.CACHE / "bt" / case
        if not (base / "detail.parquet").exists():
            r = predict.run(BT / case / "test", base, log=lambda *x: None, models_dir=md)
            r["detail"].to_parquet(base / "detail.parquet")
        sub = base
        t0 = time.time()
        if name != "baseline":
            det = pd.read_parquet(base / "detail.parquet").drop(columns="shed")
            det = plan_all_risk(det, ErrorPool(pool_with_pred(md / "task_c_resid.parquet")), **opts)
            sub = C.CACHE / "bt" / f"{case}_{name}"
            sub.mkdir(parents=True, exist_ok=True)
            for f in "ab":
                (sub / f"submission_{f}.csv").write_bytes((base / f"submission_{f}.csv").read_bytes())
            det.sort_values("row_id")[["row_id", "shed"]].to_csv(sub / "submission_c.csv", index=False)
        out[case] = score(BT / case, sub)["C_cost"]
        print(name, case, round(out[case]), f"({time.time() - t0:.0f}s)", flush=True)
    print(name, "mean", round(sum(out.values()) / 4))
    (C.CACHE / "bt" / f"{name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
