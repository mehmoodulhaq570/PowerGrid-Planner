"""Step 1: hazard model variants on both folds (no early stopping, nothing chosen inside a fold)."""
import sys
from common import *
import hazard as hz
S = Path(sys.argv[1]); oof = sys.argv[2] if len(sys.argv) > 2 else OOF
d, h = load(oof)
trips = pd.read_parquet(ROOT / "dataset/processed/train/trips.parquet")
fd, fh = fold_masks(d.date), fold_masks(h.date)
base = {f[0]: pd.read_parquet(S / f"base_{f[0]}.parquet") for f in fd}
ALL = {"core": {}, "+pickup": dict(opts=["pickup"]), "+season": dict(opts=["season"]), "+holiday": dict(opts=["holiday"]),
       "+night": dict(opts=["night"]), "+loadlow": dict(opts=["loadlow"]), "feeder sd 0.4": dict(sd_f=.4),
       "feeder sd 1.2": dict(sd_f=1.2), "+pickup2": dict(opts=["pickup2"]), "+pickup+shednow": dict(opts=["pickup", "shednow"]),
       "+pickup2+shednow": dict(opts=["pickup2", "shednow"])}
V = {k: ALL[k] for k in sys.argv[3].split(",")} if len(sys.argv) > 3 else ALL
for name, kw in V.items():
    line = []
    for fn in fd:
        va = fd[fn][1]; hv = h[fh[fn][1]]
        m = hz.fit(h[fh[fn][0]], trips, **kw)
        o = d.loc[va, KB + ["y"]].merge(hz.predict(hv, trips, m), on=KB, how="left")
        y, p, b = o.y.values, o.p_haz.values, base[fn[0]].base.values
        mix = lambda w: roc_auc_score(y, w * logit(p) + (1 - w) * logit(b))
        rng = np.random.default_rng(0); sim = np.mean([roc_auc_score(rng.random(len(p)) < p, p) for _ in range(20)])
        line.append(f"{fn[0]}: base {roc_auc_score(y, b):.4f} haz {roc_auc_score(y, p):.4f} mix.3/.5/.7 {mix(.3):.4f} {mix(.5):.4f} {mix(.7):.4f} self-sim {sim:.3f} mean p/y {p.mean():.3f}/{y.mean():.3f}")
        if name == "core":
            base[fn[0]].assign(haz=p).to_parquet(S / f"core_{fn[0]}.parquet")
            print({k: round(v, 2) for k, v in m["coef"].items() if not k.startswith("F")})
    print(f"{name:15s}", " | ".join(line), flush=True)
