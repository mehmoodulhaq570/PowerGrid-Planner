"""Current model on both folds: early stopping on the fold (as in src/) and with the fixed final rounds."""
import sys, time
from common import *
import lightgbm as lgb
S = Path(sys.argv[1]); oof = sys.argv[2] if len(sys.argv) > 2 else OOF
ah.HOUR_PARAMS["num_threads"] = 1
R = lgb.Booster(model_file=str(ROOT / "models/task_a_hourly_yh_s42.txt")).num_trees()
d, h = load(oof); t0 = time.time()
fd, fh = fold_masks(d.date), fold_masks(h.date)
for fn in fd:
    tr, va = fd[fn]
    a, b = add_rates(h[fh[fn][0]], d[tr]), add_rates(h[fh[fn][1]], d[tr])
    p, _, it = ah.fit_predict(a, b, ["yh"])
    ms = ah.fit_predict(a, None, ["yh"], {"yh": R})[1]
    pf = np.mean([m.predict(b[ah.HCOLS]) for *_, m in ms], axis=0)
    o = d.loc[va, KB + ["y"]].copy()
    o["base_es"], o["base"] = blocks(d[va], b, p), blocks(d[va], b, pf)
    o.to_parquet(S / f"base_{fn[0]}.parquet")
    print(fn, "early stop", it, round(roc_auc_score(o.y, o.base_es), 4), "| fixed", R, round(roc_auc_score(o.y, o.base), 4), round(time.time() - t0), flush=True)
