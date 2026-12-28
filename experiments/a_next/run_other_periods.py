"""Extra check: periods that no fold and no choice used (7 days dropped on each side). Settings as final, both models."""
import sys
from common import *
import hazard as hz, task_a_next as T
oof = sys.argv[1] if len(sys.argv) > 1 else OOF
TH = T.load_model(HERE / "models")["threshold"]
d, h = load(oof); trips = pd.read_parquet(T.TRIPS); ah.HOUR_PARAMS["num_threads"] = 1; g = pd.Timedelta(days=7)
for lo, hi in (("2025-03-08", "2025-06-15"), ("2025-11-10", "2026-04-20")):
    lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
    tr, va = ~d.date.between(lo - g, hi + g), d.date.between(lo, hi); ht, hv = ~h.date.between(lo - g, hi + g), h.date.between(lo, hi)
    a, b = add_rates(h[ht], d[tr]), add_rates(h[hv], d[tr])
    p0 = blocks(d[va], b, np.mean([m.predict(b[ah.HCOLS]) for *_, m in ah.fit_predict(a, None, ["yh"], {"yh": 186})[1]], axis=0))
    o = d.loc[va, KB + ["y"]].merge(hz.predict(b, trips, hz.fit(a, trips, T.OPTS)), on=KB, how="left"); y, p1 = o.y.values, o.p_haz.values
    c = T.expected_f1_cut(p1)
    print(lo.date(), hi.date(), "trips", int(y.sum()), "AUC now %.4f new %.4f" % (roc_auc_score(y, p0), roc_auc_score(y, p1)), "change %+.4f [%+.4f, %+.4f] P(>0) %.3f" % boot_auc(y, p0, p1, o.date),
          "| F1 now@.145 %.3f new@fixed cut %.3f expected rule %.3f (cut %.3f)" % (f1_score(y, p0 >= .145), f1_score(y, p1 >= TH), f1_score(y, p1 >= c), c), flush=True)
