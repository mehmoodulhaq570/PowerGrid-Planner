"""Were the shapes only seen because we looked at the validation days? Refit with other window lengths and
thresholds on the TRAINING part of each fold only; report the training log-likelihood gain over the core model."""
import sys
from common import *
import hazard as hz
from scipy.special import expit, ndtr
d, h = load(sys.argv[1] if len(sys.argv) > 1 else OOF)
trips = pd.read_parquet(ROOT / "dataset/processed/train/trips.parquet")
fh = fold_masks(h.date)
def ll(ht, m, X):
    z = m["intercept"] + X @ np.array(list(m["coef"].values())); t = ht.yh.values
    return float(t @ z - np.logaddexp(0, z).sum())
for fn in fh:
    ht = h[fh[fn][0]]; s = hz.last_trip_hours(ht, trips, True); B0 = hz.base_matrix(ht)
    def run(win=48, storm=35, heat=41):
        hz.WINDOW = win
        orig = hz.base_matrix
        def bm(x, opts=()):
            X = orig(x, opts); X["storm"] = (x.w_wind_kmh > storm).astype(float).values
            X["heat"] = ndtr((x.w_temp_c.fillna(25).values - heat) / .8); return X
        hz.base_matrix = bm
        m = hz.fit(ht, trips); X = bm(ht); X["excited"] = (s < win).astype(float); X["down"] = (s <= 1).astype(float)
        r = ll(ht, m, X.values); hz.base_matrix, hz.WINDOW = orig, 48
        return r
    l0 = run()
    print(fn[0], "window", {w: round(run(win=w) - l0, 1) for w in (12, 24, 36, 44, 46, 47, 49, 50, 54, 60, 72, 96)}, flush=True)
    print(fn[0], "storm", {w: round(run(storm=w) - l0, 1) for w in (15, 20, 25, 45, 55)}, "heat", {w: round(run(heat=w) - l0, 1) for w in (36, 38, 39, 40, 42, 43)}, flush=True)
