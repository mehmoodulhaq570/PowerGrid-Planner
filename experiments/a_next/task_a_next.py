"""Task A candidate: train and predict with the compact hazard model (hazard.py).

Train on all days:        python experiments/a_next/task_a_next.py [--oof FILE] [--out DIR]
Leave a period out:       python experiments/a_next/task_a_next.py --exclude 2025-06-23 2025-11-08 --out DIR
In a pipeline:            M = load_model(DIR);  a, prob = predict_a(fa, fb, pred_b, M, res["trips"])
Same inputs and output as predict.predict_a, plus the cleaned trip log (the 48-hour window needs trip hours,
which the block counts in `fa` do not keep). The cut-off is chosen on the two validation folds."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import KB, OOF, ROOT, ah, best_f1, blocks, f1_score, fold_masks, load, roc_auc_score  # noqa: F401
import hazard as hz

OPTS = ["pickup2"]
FILE = "task_a_hazard.json"
TRIPS = ROOT / "dataset" / "processed" / "train" / "trips.parquet"


def train(oof=OOF, exclude=None, out=None, threshold=None) -> dict:
    """exclude=(first, last): target days in this period are not used for training. The cut-off comes from the
    folds unless given (backtest: pass the final one, like src/backtest.py does)."""
    d, h = load(oof)
    trips = pd.read_parquet(TRIPS)
    m, cv = {}, {}
    if threshold is None:
        ys, ps, fd, fh = [], [], fold_masks(d["date"]), fold_masks(h["date"])
        for fn, (_, va) in fd.items():
            f = hz.fit(h[fh[fn][0]], trips, OPTS)
            o = d.loc[va, KB + ["y"]].merge(hz.predict(h[fh[fn][1]], trips, f), on=KB, how="left")
            ys.append(o["y"].values), ps.append(o["p_haz"].values)
            cv[fn] = dict(auc=float(roc_auc_score(ys[-1], ps[-1])))
        threshold, pooled = best_f1(np.concatenate(ys), np.concatenate(ps))
        for fn, y, p in zip(fd, ys, ps):
            cv[fn]["f1"] = float(f1_score(y, p >= threshold))
        m["pooled_f1"] = float(pooled)
    keep = np.ones(len(h), bool)
    if exclude is not None:
        lo, hi = map(pd.Timestamp, exclude)
        keep = ((h["date"] < lo) | (h["date"] > hi)).values
    m = dict(hz.fit(h[keep], trips, OPTS), threshold=float(threshold), cv=cv, exclude=exclude and list(exclude), **m)
    if out is not None:
        from pathlib import Path
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / FILE).write_text(json.dumps(m, indent=1))
    return m


def load_model(folder) -> dict:
    from pathlib import Path
    return json.loads((Path(folder) / FILE).read_text())


def predict_a(fa, fb, pred_b, M, trips):
    """-> (fa with trip_prob, probabilities in the row order of fa)."""
    h = ah.hourly_frame(fb, fa, np.asarray(pred_b))
    p = hz.predict(h, trips, M).rename(columns={"p_haz": "trip_prob"})
    a = fa.merge(p, on=[k for k in ["window_id"] + KB if k in p.columns], how="left")
    return a, a["trip_prob"].fillna(a["trip_prob"].mean()).values


def expected_f1_cut(p) -> float:
    """Cut-off with the best expected F1 over all rows of the folder, if the probabilities are right. No labels."""
    s = np.sort(np.asarray(p))[::-1]
    return float(s[np.argmax(2 * np.cumsum(s) / (np.arange(1, len(s) + 1) + s.sum()))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", default=str(OOF))
    ap.add_argument("--out", default=str(ROOT / "experiments" / "a_next" / "models"))
    ap.add_argument("--exclude", nargs=2)
    ap.add_argument("--threshold", type=float)
    x = ap.parse_args()
    r = train(x.oof, x.exclude, x.out, x.threshold)
    print("cut-off", round(r["threshold"], 3), "pooled F1", r.get("pooled_f1"), r["cv"])
