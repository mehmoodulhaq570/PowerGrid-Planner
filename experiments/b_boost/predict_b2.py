"""Task B forecast with the boosted model. No torch, LightGBM or CatBoost needed: numpy and pandas only.

    from predict_b2 import predict_b2
    out = predict_b2(clean.clean_folder(folder, feeders), feeders, calendar, model_dir)
    -> window_id, feeder_id, date, hour, demand_mw

Command line: python experiments/b_boost/predict_b2.py <test_folder> <out.csv> [<model_dir>]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
import weather_filter as wf  # noqa: E402
from features_b2 import features, repair, test_windows  # noqa: E402
from normal_model import NormalModel  # noqa: E402

CARRY = ["r_last", "r_last3", "r_day1"]


# ----------------------------------------------------------------------------- small correction trees (CatBoost, read as arrays)
def tree_arrays(js: dict) -> dict:
    """CatBoost JSON (symmetric trees, number features only) -> arrays for tree_predict()."""
    T = js["oblivious_trees"]
    depth = max(len(t["splits"]) for t in T)
    feat, bord = np.zeros((len(T), depth), int), np.full((len(T), depth), np.inf, np.float32)
    leaf = np.zeros((len(T), 2 ** depth))
    for i, t in enumerate(T):
        for j, s in enumerate(t["splits"]):
            feat[i, j], bord[i, j] = s["float_feature_index"], s["border"]
        leaf[i, :len(t["leaf_values"])] = t["leaf_values"]
    scale, bias = js["scale_and_bias"]
    return dict(t_feat=feat, t_bord=bord, t_leaf=leaf * scale, t_bias=np.array(bias, float).ravel())


def tree_predict(X: np.ndarray, P: dict) -> np.ndarray:
    X = np.asarray(X, np.float32)
    out = np.full(len(X), float(P["t_bias"][0]))
    for f, b, l in zip(P["t_feat"], P["t_bord"], P["t_leaf"]):
        i = np.zeros(len(X), int)
        for j in range(len(f)):
            i += (X[:, f[j]] > b[j]).astype(int) << j          # empty values count as smallest, like CatBoost
        out += l[i]
    return out


# ----------------------------------------------------------------------------- forecast
def load(md) -> dict:
    md = Path(md)
    with np.load(md / "correction.npz") as z:
        extra = {k: z[k] for k in z.files}
    return dict(M=NormalModel.load(md / "normal_model.npz"), x=extra, meta=json.loads((md / "meta.json").read_text()))


def apply_model(fb: pd.DataFrame, B: dict) -> np.ndarray:
    """formula forecast + error carried over from the last hours + small tree correction (all as a share of the use)."""
    c = (np.nan_to_num(fb[CARRY].values) * B["x"]["carry"][fb["hour"].values]).sum(1)
    e = c + tree_predict(fb[B["meta"]["tree_features"]].values, B["x"])
    return np.clip(fb["base"].values + fb["use"].values * np.clip(e, -0.3, 0.3), 0, None)


def predict_b2(res: dict, feeders: pd.DataFrame, cal: pd.DataFrame, model_dir, clean_weather: bool = True) -> pd.DataFrame:
    B = load(model_dir)
    ids = B["meta"]["feeders"]
    fe = feeders.set_index("feeder_id")
    miss = set(res["task_b"]["feeder_id"]) - set(ids)
    if miss:
        raise ValueError(f"feeders not in the trained model: {sorted(miss)}")
    fe = fe.reindex(ids).reset_index()
    m = res["meter"]
    tab = repair(m[m["feeder_id"].isin(ids)], res["weather"], cal, fe, B["M"])
    p = test_windows(tab, res["weather"], cal, fe, res["task_b"].groupby("window_id")["date"].first())
    if clean_weather:
        p.W, _ = wf.apply(p.W, B["x"])
    fb = features(p, B["M"], fe)
    fb["demand_mw"] = apply_model(fb, B)
    return fb[["window_id", "feeder_id", "date", "hour", "demand_mw"]]


def main():
    from clean import clean_folder
    folder, out = Path(sys.argv[1]), sys.argv[2]
    md = sys.argv[3] if len(sys.argv) > 3 else HERE / "models"
    st = lambda n: next(q for q in [folder / n, folder.parent / n] if q.exists())
    feeders, cal = pd.read_csv(st("feeders.csv"), parse_dates=["commissioned"]), pd.read_csv(st("calendar.csv"), parse_dates=["date"])
    res = clean_folder(folder, feeders)
    r = predict_b2(res, feeders, cal, md)
    res["task_b"].merge(r, on=["window_id", "feeder_id", "date", "hour"], how="left")[["row_id", "demand_mw"]].to_csv(out, index=False)


if __name__ == "__main__":
    main()
