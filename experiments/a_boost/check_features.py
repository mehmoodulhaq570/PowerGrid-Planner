"""Step 1 checks: test rows line up, train vs test features look alike, baselines per fold.
Run: python src/check_features.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, PROC, fold_masks  # noqa: E402

trb = pd.read_parquet(FEAT / "train_b.parquet")
teb = pd.read_parquet(FEAT / "test_b.parquet")
tra = pd.read_parquet(FEAT / "train_a.parquet")
tea = pd.read_parquet(FEAT / "test_a.parquet")

print("=== 1. test rows line up with task files")
rows_b = pd.read_parquet(PROC / "test" / "task_b.parquet")
rows_a = pd.read_parquet(PROC / "test" / "task_a.parquet")
jb = rows_b.merge(teb, on=["window_id", "feeder_id", "date", "hour"], how="left")
ja = rows_a.merge(tea, on=["window_id", "feeder_id", "date", "block"], how="left", suffixes=("", "_f"))
print(f"task_b rows {len(rows_b)}, matched {jb['med7'].notna().sum()} | task_a rows {len(rows_a)}, "
      f"matched {ja['level7'].notna().sum()}, complaints equal: {(ja['complaints_prev'] == ja['complaints']).all()}")

print("\n=== 2. train (Jul-Oct 2025) vs test feature means")
season = trb[(trb.date >= "2025-07-01") & (trb.date <= "2025-10-31")]
cols = ["med7", "level7", "valid7", "lag1_rel", "trend", "shed_frac_h", "shed_hours7", "off_hours7", "trips7",
        "volt7", "w_temp_c", "w_humidity", "w_temp_c_diff", "w_tmean_diff"]
cmp = pd.DataFrame({"train_JulOct25": season[cols].mean(), "test": teb[cols].mean()}).round(3)
print(cmp.to_string())
sa = tra[(tra.date >= "2025-07-01") & (tra.date <= "2025-10-31")]
print("complaints mean train(Jul-Oct, prev-day) vs test:", round(sa.complaints.mean(), 2), round(tea.complaints.mean(), 2))

print("\n=== 3. Task B baselines (RMSE MW on trusted hours)")
d = trb[trb.y.notna()]
for name, (tr_m, va_m) in fold_masks(d.date).items():
    v = d[va_m]
    out = {b: np.sqrt(np.mean((v.y - v[b].fillna(v.level7)) ** 2)) for b in ["med7", "mean7", "lag1", "lag7"]}
    out["level7 (flat)"] = np.sqrt(np.mean((v.y - v.level7) ** 2))
    print(f"{name}: train rows {tr_m.sum():,}  val rows {va_m.sum():,}  |  " +
          "  ".join(f"{k} {x:.3f}" for k, x in out.items()) + f"  | y std {v.y.std():.3f}")

print("\n=== 4. Task A baselines (ROC-AUC)")
a = tra[tra.y.notna()]
for name, (tr_m, va_m) in fold_masks(a.date).items():
    v, t = a[va_m], a[tr_m]
    rate = t.groupby("feeder_id").y.mean()
    out = {"trips7": roc_auc_score(v.y, v.trips7), "complaints": roc_auc_score(v.y, v.complaints.fillna(0)),
           "feeder rate (train)": roc_auc_score(v.y, v.feeder_id.map(rate)),
           "peak_cap": roc_auc_score(v.y, v.peak_cap.fillna(0))}
    print(f"{name}: val rows {len(v):,}, trip rate {v.y.mean():.3f}  |  " +
          "  ".join(f"{k} {x:.3f}" for k, x in out.items()))
