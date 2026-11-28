"""Hyperparameter search + other model types, compared with our current models on the same 2 folds.

Task A (trip risk, ROC-AUC, higher is better):
  current LightGBM, LightGBM random search (30 trials), XGBoost (6 settings),
  logistic regression (baseline), blend of best LightGBM + best XGBoost.
Task B (demand, RMSE in MW, lower is better):
  current blend (LightGBM raw + relative), LightGBM search at a faster learning rate (current
  settings re-run at the same rate for a fair comparison), best search setting confirmed at 0.05,
  XGBoost (2 settings), Ridge (baseline), blends with XGBoost.

A model or setting "wins" only if it beats the current model on BOTH folds.
Output: results/model_search_{a,b}.csv and results/MODEL_SEARCH_{A,B}.md

Run: python src/model_search.py a [threads]
     python src/model_search.py b [threads]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEAT, fold_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
TASK = sys.argv[1] if len(sys.argv) > 1 else "a"
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rng = np.random.default_rng(123)
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def best_f1(y, p):
    ths = np.linspace(0.02, 0.6, 117)
    return max(f1_score(y, p >= t) for t in ths)


def lin_prep(tr, va, cols):
    med = tr[cols].median()
    sc = StandardScaler().fit(tr[cols].fillna(med))
    return sc.transform(tr[cols].fillna(med)), sc.transform(va[cols].fillna(med))


def to_md(df, path, title, metric, better):
    lines = [f"# {title}", "", f"Metric: {metric} ({better}). Same two folds for every model.",
             "**Wins** = better than the current model on both folds.", "",
             "| Model | Fold A | Fold B | Mean | vs current (mean) | Wins | Best parameters |",
             "|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['model']} | {r['fold_A']:.4f} | {r['fold_B']:.4f} | {r['mean']:.4f} | "
                     f"{r['delta']:+.4f} | {'yes' if r['wins'] else 'no'} | {r['params']} |")
    path.write_text("\n".join(lines) + "\n")


# ============================================================================ Task A
def task_a():
    from train_a import PARAMS, add_rates, block_pred_features
    meta = json.loads((MODELS / "task_a_meta.json").read_text())
    cols = meta["features"]
    fa = pd.read_parquet(FEAT / "train_a.parquet")
    fb = pd.read_parquet(FEAT / "train_b.parquet").merge(
        pd.read_parquet(FEAT / "train_b_oof.parquet")[["date", "feeder_id", "hour", "pred_oof"]],
        on=["date", "feeder_id", "hour"], how="left")
    fa = fa.merge(block_pred_features(fb, fb["pred_oof"].values), on=["date", "feeder_id", "block"], how="left")
    d = fa[fa["y"].notna()].reset_index(drop=True)
    folds = {}
    for f, (trm, vam) in fold_masks(d["date"]).items():
        folds[f[0]] = (add_rates(d[trm], d[trm]), add_rates(d[vam], d[trm]))

    rows, preds = [], {}

    def run_lgb(name, params, seeds=(42,)):
        sc, f1s, pr, iters = {}, {}, {}, {}
        for f, (tr, va) in folds.items():
            ps = []
            for s in seeds:
                p = dict(PARAMS, num_threads=THREADS, seed=s, **params)
                m = lgb.train(p, lgb.Dataset(tr[cols], tr["y"]), 4000,
                              valid_sets=[lgb.Dataset(va[cols], va["y"])],
                              callbacks=[lgb.early_stopping(150, verbose=False)])
                ps.append(m.predict(va[cols], num_iteration=m.best_iteration))
                iters[f] = m.best_iteration
            pr[f] = np.mean(ps, axis=0)
            sc[f] = roc_auc_score(va["y"], pr[f])
            f1s[f] = best_f1(va["y"].values, pr[f])
        preds[name] = pr
        return sc, f1s, iters

    def add(name, sc, f1s, params):
        rows.append(dict(model=name, fold_A=sc["A"], fold_B=sc["B"], f1_A=f1s["A"], f1_B=f1s["B"],
                         params=params))

    # current (3 seeds, as in the final model)
    sc, f1s, it = run_lgb("current LightGBM (3 seeds)", {}, seeds=(42, 7, 2024))
    add("current LightGBM (3 seeds)", sc, f1s, "leaves 15, min_leaf 200, lr 0.03, ff 0.8, bf 0.8, l2 5")
    cur = sc
    log(f"current: A {sc['A']:.4f} B {sc['B']:.4f}")
    sc, f1s, it = run_lgb("current LightGBM (1 seed)", {})
    add("current LightGBM (1 seed)", sc, f1s, "same, seed 42 only")
    cur1 = sc

    # LightGBM random search (1 seed, compared with current 1 seed)
    trials = []
    for i in range(30):
        p = dict(num_leaves=int(rng.choice([7, 11, 15, 23, 31])),
                 min_data_in_leaf=int(rng.choice([50, 100, 200, 300, 500])),
                 learning_rate=float(rng.choice([0.01, 0.02, 0.03, 0.05])),
                 feature_fraction=round(float(rng.uniform(0.4, 0.9)), 2),
                 bagging_fraction=round(float(rng.uniform(0.6, 1.0)), 2),
                 lambda_l2=float(rng.choice([0, 1, 5, 10, 20])),
                 lambda_l1=float(rng.choice([0, 0.5, 2])),
                 max_depth=int(rng.choice([-1, 4, 6])),
                 extra_trees=bool(rng.choice([False, True])))
        sc, f1s, it = run_lgb(f"lgb_trial_{i}", p)
        trials.append((p, sc, f1s, it))
        log(f"LGB trial {i:2d}: A {sc['A']:.4f} B {sc['B']:.4f}  {p}")
    trials.sort(key=lambda t: -(t[1]["A"] + t[1]["B"]))
    bp, bsc, bf1, bit = trials[0]
    add("LightGBM tuned (best of 30, 1 seed)", bsc, bf1, json.dumps(bp) + f" trees {bit}")
    # confirm best setting with 3 seeds (same as current final)
    sc, f1s, it = run_lgb("LightGBM tuned (3 seeds)", bp, seeds=(42, 7, 2024))
    add("LightGBM tuned (3 seeds)", sc, f1s, "best of 30, 3 seeds")
    log(f"tuned 3 seeds: A {sc['A']:.4f} B {sc['B']:.4f}")
    json.dump(dict(best=bp, trees=bit, top5=[(t[0], t[1]) for t in trials[:5]]),
              open(RES / "best_params_a_lgb.json", "w"), indent=2, default=float)

    # XGBoost
    xbest = None
    for depth in [3, 4, 6]:
        for mcw in [5, 20]:
            p = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", eta=0.03,
                     max_depth=depth, min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8,
                     reg_lambda=5, nthread=THREADS, seed=42)
            sc, f1s, pr = {}, {}, {}
            for f, (tr, va) in folds.items():
                dtr, dva = xgb.DMatrix(tr[cols], tr["y"]), xgb.DMatrix(va[cols], va["y"])
                m = xgb.train(p, dtr, 4000, evals=[(dva, "va")], early_stopping_rounds=150, verbose_eval=False)
                pr[f] = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
                sc[f] = roc_auc_score(va["y"], pr[f])
                f1s[f] = best_f1(va["y"].values, pr[f])
            log(f"XGB depth {depth} mcw {mcw}: A {sc['A']:.4f} B {sc['B']:.4f}")
            if xbest is None or sc["A"] + sc["B"] > xbest[1]["A"] + xbest[1]["B"]:
                xbest = (dict(max_depth=depth, min_child_weight=mcw, eta=0.03, subsample=0.8,
                              colsample_bytree=0.8, reg_lambda=5), sc, f1s, pr)
    add("XGBoost (best of 6)", xbest[1], xbest[2], json.dumps(xbest[0]))
    preds["xgb"] = xbest[3]

    # logistic regression baseline
    sc, f1s = {}, {}
    for f, (tr, va) in folds.items():
        Xtr, Xva = lin_prep(tr, va, cols)
        m = LogisticRegression(C=0.5, max_iter=2000).fit(Xtr, tr["y"])
        p = m.predict_proba(Xva)[:, 1]
        sc[f], f1s[f] = roc_auc_score(va["y"], p), best_f1(va["y"].values, p)
    add("Logistic regression (baseline)", sc, f1s, "C 0.5, standardized, NaN = median")
    log(f"logistic: A {sc['A']:.4f} B {sc['B']:.4f}")

    # blends (rank average is safer when the models' probability scales differ)
    for name, members in [("Blend: current LGB + XGBoost", ["current LightGBM (3 seeds)", "xgb"]),
                          ("Blend: tuned LGB + XGBoost", ["LightGBM tuned (3 seeds)", "xgb"]),
                          ("Blend: current + tuned LGB + XGBoost",
                           ["current LightGBM (3 seeds)", "LightGBM tuned (3 seeds)", "xgb"])]:
        sc, f1s = {}, {}
        for f, (tr, va) in folds.items():
            p = np.mean([pd.Series(preds[m][f]).rank(pct=True).values for m in members], axis=0)
            sc[f], f1s[f] = roc_auc_score(va["y"], p), best_f1(va["y"].values, p)
        add(name, sc, f1s, "rank average")
        log(f"{name}: A {sc['A']:.4f} B {sc['B']:.4f}")

    t = pd.DataFrame(rows)
    t["mean"] = (t["fold_A"] + t["fold_B"]) / 2
    t["delta"] = t["mean"] - (cur["A"] + cur["B"]) / 2
    t["wins"] = (t["fold_A"] > cur["A"]) & (t["fold_B"] > cur["B"])
    t.loc[t["model"].str.startswith("current"), "wins"] = False
    t.to_csv(RES / "model_search_a.csv", index=False)
    to_md(t, RES / "MODEL_SEARCH_A.md", "Task A: trip risk, model comparison", "ROC-AUC", "higher is better")
    log("saved results/model_search_a.csv and MODEL_SEARCH_A.md")
    print(t[["model", "fold_A", "fold_B", "mean", "delta", "wins", "f1_A", "f1_B"]].round(4).to_string())


# ============================================================================ Task B
def task_b():
    from train_b import PARAMS, feature_cols, prep
    df = prep(pd.read_parquet(FEAT / "train_b.parquet"))
    d = df[df["y"].notna() & df["level7"].notna()].reset_index(drop=True)
    cols = feature_cols(d, True)
    folds = {f[0]: (d[trm], d[vam]) for f, (trm, vam) in fold_masks(d["date"]).items()}
    rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
    rows, preds = [], {}

    def run_lgb(params, kind="raw", lr=0.05):
        sc, pr, it = {}, {}, {}
        for f, (tr, va) in folds.items():
            ytr = tr["y"] / tr["level7"] if kind == "relative" else tr["y"]
            yva = va["y"] / va["level7"] if kind == "relative" else va["y"]
            p = dict(PARAMS, num_threads=THREADS, learning_rate=lr, **params)
            dtr = lgb.Dataset(tr[cols], ytr, categorical_feature=["feeder_idx"])
            m = lgb.train(p, dtr, 5000, valid_sets=[lgb.Dataset(va[cols], yva, reference=dtr)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            q = m.predict(va[cols], num_iteration=m.best_iteration)
            pr[f] = np.clip(q * va["level7"].values if kind == "relative" else q, 0, None)
            sc[f], it[f] = rmse(va["y"], pr[f]), m.best_iteration
        return sc, pr, it

    def add(name, sc, params):
        rows.append(dict(model=name, fold_A=sc["A"], fold_B=sc["B"], params=params))

    # current blend at lr 0.05
    sc_r, pr_r, _ = run_lgb({}, "raw")
    log(f"current raw: A {sc_r['A']:.4f} B {sc_r['B']:.4f}")
    sc_l, pr_l, _ = run_lgb({}, "relative")
    log(f"current relative: A {sc_l['A']:.4f} B {sc_l['B']:.4f}")
    preds["raw"], preds["rel"] = pr_r, pr_l
    cur = {f: rmse(folds[f][1]["y"], (pr_r[f] + pr_l[f]) / 2) for f in folds}
    add("current blend (LGB raw + relative)", cur, "leaves 63, min_leaf 100, lr 0.05, ff 0.8, bf 0.8, l2 1")
    add("current LGB raw only", sc_r, "same")
    add("current LGB relative only", sc_l, "same")
    log(f"current blend: A {cur['A']:.4f} B {cur['B']:.4f}")

    # Ridge baseline
    sc = {}
    for f, (tr, va) in folds.items():
        Xtr, Xva = lin_prep(tr, va, cols)
        sc[f] = rmse(va["y"], np.clip(Ridge(alpha=1.0).fit(Xtr, tr["y"]).predict(Xva), 0, None))
    add("Ridge regression (baseline)", sc, "alpha 1, standardized, NaN = median")
    log(f"ridge: A {sc['A']:.4f} B {sc['B']:.4f}")

    # XGBoost (raw target)
    xb = None
    for depth in [6, 8]:
        p = dict(objective="reg:squarederror", tree_method="hist", eta=0.05, max_depth=depth,
                 min_child_weight=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=1, nthread=THREADS, seed=42)
        sc, pr = {}, {}
        for f, (tr, va) in folds.items():
            dtr, dva = xgb.DMatrix(tr[cols], tr["y"]), xgb.DMatrix(va[cols], va["y"])
            m = xgb.train(p, dtr, 5000, evals=[(dva, "va")], early_stopping_rounds=100, verbose_eval=False)
            pr[f] = np.clip(m.predict(dva, iteration_range=(0, m.best_iteration + 1)), 0, None)
            sc[f] = rmse(va["y"], pr[f])
        log(f"XGB depth {depth}: A {sc['A']:.4f} B {sc['B']:.4f}")
        if xb is None or sc["A"] + sc["B"] < xb[1]["A"] + xb[1]["B"]:
            xb = (f"depth {depth}, eta 0.05, min_child_weight 20, subsample 0.8, colsample 0.8", sc, pr)
    add("XGBoost (best of 2)", xb[1], xb[0])
    preds["xgb"] = xb[2]
    for name, w in [("Blend: current + XGBoost (equal thirds)", (1 / 3, 1 / 3, 1 / 3)),
                    ("Blend: current 80% + XGBoost 20%", (0.4, 0.4, 0.2))]:
        sc = {f: rmse(folds[f][1]["y"], w[0] * pr_r[f] + w[1] * pr_l[f] + w[2] * preds["xgb"][f]) for f in folds}
        add(name, sc, "weights raw/relative/xgb " + "/".join(f"{x:.2f}" for x in w))
        log(f"{name}: A {sc['A']:.4f} B {sc['B']:.4f}")

    # LightGBM search at lr 0.1 (fast), current settings re-run at 0.1 as the reference
    ref, _, _ = run_lgb({}, "raw", lr=0.1)
    log(f"current raw @0.1: A {ref['A']:.4f} B {ref['B']:.4f}")
    grid = [dict(num_leaves=127, min_data_in_leaf=100), dict(num_leaves=63, min_data_in_leaf=300),
            dict(num_leaves=63, min_data_in_leaf=50, lambda_l2=10.0), dict(num_leaves=63, feature_fraction=0.6),
            dict(num_leaves=63, feature_fraction=1.0, bagging_fraction=1.0), dict(num_leaves=31, min_data_in_leaf=50),
            dict(num_leaves=127, min_data_in_leaf=300, lambda_l2=5.0), dict(num_leaves=63, extra_trees=True)]
    best = None
    for g in grid:
        sc, _, _ = run_lgb(g, "raw", lr=0.1)
        log(f"LGB @0.1 {g}: A {sc['A']:.4f} B {sc['B']:.4f}")
        if all(sc[f] < ref[f] for f in folds) and (best is None or sc["A"] + sc["B"] < best[1]["A"] + best[1]["B"]):
            best = (g, sc)
    add("current LGB raw @ lr 0.1 (search reference)", ref, "current settings, lr 0.1")
    if best:
        add("LGB raw tuned @ lr 0.1 (best of 8)", best[1], json.dumps(best[0]))
        # confirm at lr 0.05 for both members, then blend
        sc_r2, pr_r2, it_r = run_lgb(best[0], "raw")
        sc_l2, pr_l2, it_l = run_lgb(best[0], "relative")
        add("LGB raw tuned @ lr 0.05", sc_r2, json.dumps(best[0]) + f" trees {it_r}")
        add("LGB relative tuned @ lr 0.05", sc_l2, json.dumps(best[0]) + f" trees {it_l}")
        tb = {f: rmse(folds[f][1]["y"], (pr_r2[f] + pr_l2[f]) / 2) for f in folds}
        add("Blend: tuned raw + tuned relative", tb, json.dumps(best[0]))
        tbx = {f: rmse(folds[f][1]["y"], (pr_r2[f] + pr_l2[f] + preds["xgb"][f]) / 3) for f in folds}
        add("Blend: tuned raw + tuned relative + XGBoost", tbx, "equal thirds")
        json.dump(dict(best=best[0], trees_raw=it_r, trees_rel=it_l), open(RES / "best_params_b_lgb.json", "w"), indent=2)
        log(f"tuned blend: A {tb['A']:.4f} B {tb['B']:.4f}")
    else:
        add("LGB raw tuned @ lr 0.1", ref, "no setting beat current on both folds")

    t = pd.DataFrame(rows)
    t["mean"] = (t["fold_A"] + t["fold_B"]) / 2
    t["delta"] = t["mean"] - (cur["A"] + cur["B"]) / 2
    t["wins"] = (t["fold_A"] < cur["A"]) & (t["fold_B"] < cur["B"])
    t.to_csv(RES / "model_search_b.csv", index=False)
    to_md(t, RES / "MODEL_SEARCH_B.md", "Task B: demand, model comparison", "RMSE in MW", "lower is better")
    log("saved results/model_search_b.csv and MODEL_SEARCH_B.md")
    print(t[["model", "fold_A", "fold_B", "mean", "delta", "wins"]].round(4).to_string())


if __name__ == "__main__":
    task_a() if TASK == "a" else task_b()
