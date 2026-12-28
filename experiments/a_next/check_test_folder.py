"""Runs on the real test folder (no labels): same rows, valid probabilities, how far it is from Submission #4."""
from common import *
import predict as P, task_a_next as T, time
from clean import clean_folder
from features import features_a, features_b, test_panel
f = ROOT / "dataset/raw/test"; fe = pd.read_csv(P.find_static(f, "feeders.csv"), parse_dates=["commissioned"]); cal = pd.read_csv(P.find_static(f, "calendar.csv"), parse_dates=["date"])
res = clean_folder(f, fe); p = test_panel(res, fe); fb = features_b(p, fe, cal); fa = features_a(p, fb); pb = P.predict_b(fb, P.load_b())
M = T.load_model(HERE / "models"); t = time.time(); a, q = T.predict_a(fa, fb, pb, M, res["trips"]); t = time.time() - t
k = ["window_id", "date", "feeder_id", "block"]
o = res["task_a"][k + ["row_id"]].merge(a[k + ["trip_prob"]], on=k, how="left").merge(pd.read_csv(ROOT / "outputs/submission_a.csv"), on="row_id", suffixes=("", "_4"))
assert len(o) == 2400 and o.trip_prob.between(0, 1).all()
c = T.expected_f1_cut(o.trip_prob)
print(f"rows {len(o)}, {t:.2f} s, rank correlation with Submission #4 {o.trip_prob.corr(o.trip_prob_4, method='spearman'):.3f}, mean p {o.trip_prob.mean():.3f} vs {o.trip_prob_4.mean():.3f}")
print(f"flags: Submission #4 {o.trip_flag.sum()}, new at {M['threshold']:.3f} {(o.trip_prob >= M['threshold']).sum()}, expected-F1 rule (cut {c:.3f}) {(o.trip_prob >= c).sum()}; same flag as #4 on {((o.trip_prob >= M['threshold']) == o.trip_flag).mean():.1%} of rows")
