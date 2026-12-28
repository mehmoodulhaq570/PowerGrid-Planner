"""Step 3: AUC change with bootstrap, then cut-off rules, judged by cross-fold F1 (choose on one fold, score on the other)."""
import sys
from common import *
import hazard as hz
S = Path(sys.argv[1]); oof = sys.argv[2] if len(sys.argv) > 2 else OOF
OPTS = ["pickup2"]
d, h = load(oof); trips = pd.read_parquet(ROOT / "dataset/processed/train/trips.parquet")
fd, fh = fold_masks(d.date), fold_masks(h.date); R = {}
for fn in fd:
    m = hz.fit(h[fh[fn][0]], trips, opts=OPTS)
    o = pd.read_parquet(S / f"base_{fn[0]}.parquet").merge(hz.predict(h[fh[fn][1]], trips, m), on=KB, how="left")
    o["mix"] = 1 / (1 + np.exp(-(logit(o.p_haz) * .7 + logit(o.base) * .3)))
    R[fn[0]] = o; o.to_parquet(S / f"final_{fn[0]}.parquet")
    for c in ("p_haz", "mix"):
        b = boot_auc(o.y.values, o.base.values, o[c].values, o.date)
        print(f"{fn[0]} {c}: AUC {roc_auc_score(o.y, o[c]):.4f} vs {roc_auc_score(o.y, o.base):.4f}  change {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}]  P(>0) {b[3]:.3f}")
    q = pd.qcut(o.p_haz, 10, duplicates="drop"); print("calibration", o.groupby(q, observed=True).agg(p=("p_haz", "mean"), y=("y", "mean")).round(3).T.to_string(header=False))
G = np.arange(.05, .4, .005)
curve = lambda y, p: np.array([f1_score(y, p >= t) for t in G])
def smooth(y, p, w=7):
    c = np.pad(curve(y, p), w // 2, mode="edge"); return G[np.argmax(np.convolve(c, np.ones(w) / w, "valid"))]
def expected(p):                       # best expected F1 if the probabilities are right: no labels used
    s = np.sort(p)[::-1]; k = np.arange(1, len(s) + 1); f = 2 * np.cumsum(s) / (k + s.sum()); return s[np.argmax(f)]
for c in ("base", "p_haz", "mix"):
    (ya, pa), (yb, pb) = [(R[k].y.values, R[k][c].values) for k in "AB"]
    row = lambda n, tb, ta: print(f"  {n:34s} A->B {f1_score(yb, pb >= tb):.3f} (cut {tb:.3f})   B->A {f1_score(ya, pa >= ta):.3f} (cut {ta:.3f})   mean {(f1_score(yb, pb >= tb) + f1_score(ya, pa >= ta)) / 2:.3f}")
    print(c, "| best possible per fold", round(curve(yb, pb).max(), 3), round(curve(ya, pa).max(), 3), "| pooled", tuple(round(x, 3) for x in best_f1(np.r_[ya, yb], np.r_[pa, pb])))
    row("best cut-off on the other fold", best_f1(ya, pa)[0], best_f1(yb, pb)[0])
    row("smoothed curve on the other fold", smooth(ya, pa), smooth(yb, pb))
    share = lambda y, p: np.mean(p >= best_f1(y, p)[0])
    row("same share flagged", np.quantile(pb, 1 - share(ya, pa)), np.quantile(pa, 1 - share(yb, pb)))
    row("half the best F1 of the other fold", best_f1(ya, pa)[1] / 2, best_f1(yb, pb)[1] / 2)
    row("expected F1, all rows, no labels", expected(pb), expected(pa))
    fl = {k: R[k].groupby("date")[c].transform(lambda s: float(expected(s.values))).values for k in "AB"}
    print(f"  {'expected F1 per day':34s} on B {f1_score(yb, pb >= fl['B']):.3f}   on A {f1_score(ya, pa >= fl['A']):.3f}")
    print("  F1 by cut-off  ", {round(t, 3): (round(f1_score(ya, pa >= t), 3), round(f1_score(yb, pb >= t), 3)) for t in (.12, .13, .14, .15, .16, .17, .18, .2)})
