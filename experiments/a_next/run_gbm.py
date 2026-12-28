"""Step 2: can trees add to the hazard model? Same folds, fixed rounds, 3 seeds.
 a) current GBM + the exact 48-hour flag   b) trees on top of the hazard log-odds (init_score), several sizes
 c) monotone constraints + 48-hour flag    d) extra-trees + 48-hour flag   e) (c) with noisy weather in training"""
import sys, time
from common import *
import hazard as hz, lightgbm as lgb
S = Path(sys.argv[1]); oof = sys.argv[2] if len(sys.argv) > 2 else OOF
d, h = load(oof); trips = pd.read_parquet(ROOT / "dataset/processed/train/trips.parquet")
fd, fh = fold_masks(d.date), fold_masks(h.date); t0 = time.time()
P = dict(ah.HOUR_PARAMS, num_threads=1)
C = ah.HCOLS + ["known"]
mono = {"pred_cap_h": 1, "w_wind_kmh": 1, "known": 1, "rate_f": 1, "rate_fb": 1, "trips7": 1, "level_cap": 1, "w_rain_mm": 1}
h["known"] = (hz.last_trip_hours(h, trips, False) < 48).astype(float)
def go(a, b, cols, par, rounds, ia=None, ib=None):
    out = 0
    for s in ah.SEEDS:
        m = lgb.train(dict(par, seed=s), lgb.Dataset(a[cols], a.yh, init_score=ia), rounds)
        out = out + m.predict(b[cols], raw_score=True) + (0 if ib is None else ib)
    return 1 / (1 + np.exp(-out / 3))
res = {}
for fn in fd:
    tr, va = fd[fn]
    a, b = add_rates(h[fh[fn][0]], d[tr]), add_rates(h[fh[fn][1]], d[tr])
    y = d.y[va].values; o = pd.read_parquet(S / f"base_{fn[0]}.parquet")
    m = hz.fit(a, trips, opts=["pickup"])
    pa, pb = (np.where(k, q1, q0) for q0, q1, k in (hz.hour_state(a, trips, m), hz.hour_state(b, trips, m)))
    ph = d.loc[va, KB].merge(hz.predict(b, trips, m), on=KB, how="left").p_haz.values
    o["haz"] = ph; print(fn[0], "hazard +pickup", round(roc_auc_score(y, ph), 4), "base", round(roc_auc_score(y, o.base), 4), flush=True)
    def rep(n, p):
        q = blocks(d[va], b, p); o[n] = q
        print(f"{fn[0]} {n:28s} {roc_auc_score(y, q):.4f}  mixed 50/50 with hazard {roc_auc_score(y, logit(q) + logit(ph)):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    rep("a: +48h flag", go(a, b, C, P, 186))
    small = dict(P, num_leaves=4, min_data_in_leaf=2000, lambda_l2=50, learning_rate=.03)
    for r in (50, 150): rep(f"b: hazard + {r} small trees", go(a, b, C, small, r, logit(pa), logit(pb)))
    mc = dict(P, monotone_constraints=[mono.get(c, 0) for c in C])
    rep("c: monotone +48h flag", go(a, b, C, mc, 186))
    rep("d: extra trees +48h flag", go(a, b, C, dict(P, extra_trees=True, learning_rate=.05), 300))
    rng = np.random.default_rng(0); an = a.copy()
    k = an.groupby(["date", "hour"]).ngroup().values; n = k.max() + 1
    an["w_temp_c"] += rng.normal(0, .8, n)[k]; an["w_humidity"] = (an.w_humidity + rng.normal(0, 4, n)[k]).clip(5, 100); an["w_wind_kmh"] *= rng.normal(1, .1, n)[k]
    rep("e: monotone, noisy weather", go(an, b, C, mc, 186))
    o.to_parquet(S / f"gbm_{fn[0]}.parquet")
