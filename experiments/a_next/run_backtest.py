"""Task A only on the 4 stored backtest cases, models trained without the case period.
Reads backtest/<case>/test and the held-out Task B models; writes nothing in backtest/."""
import sys
from common import *
import predict as P, task_a_next as T
from backtest import BT, CASES, PERIODS
from clean import clean_folder
from features import features_a, features_b, test_panel
S = Path(sys.argv[1]); oof = sys.argv[2] if len(sys.argv) > 2 else OOF
final = T.load_model(ROOT / "experiments/a_next/models"); rows, allr = [], []
H = {k: T.train(oof, v, S / f"held_{k}", final["threshold"]) for k, v in PERIODS.items()}
for name, (per, *_ ) in CASES.items():
    f = BT / name / "test"
    fe = pd.read_csv(BT / name / "feeders.csv", parse_dates=["commissioned"]); cal = pd.read_csv(BT / name / "calendar.csv", parse_dates=["date"])
    res = clean_folder(f, fe); p = test_panel(res, fe); fb = features_b(p, fe, cal); fa = features_a(p, fb)
    M = P.load_models(BT / f"models_{per}"); pb = P.predict_b(fb, M)
    a0, q0 = P.predict_a(fa, fb, pb, M); a1, q1 = T.predict_a(fa, fb, pb, H[per], res["trips"])
    k = ["window_id", "date", "feeder_id", "block"]
    a = a0[k].assign(q0=q0).merge(a1[k].assign(q1=q1), on=k)
    a = res["task_a"][k + ["row_id"]].merge(a, on=k).merge(pd.read_csv(BT / name / "answers/answer_a.csv"), on="row_id")
    # the plug-in cut-off sees every row in the folder, labels never
    cut = T.expected_f1_cut(a.q1); a = a[a.trip.notna()]; y = a.trip.astype(int)
    rows.append(dict(case=name, auc_now=roc_auc_score(y, a.q0), auc_new=roc_auc_score(y, a.q1), f1_now=f1_score(y, a.q0 >= M["a_meta"]["threshold"]),
                     f1_new=f1_score(y, a.q1 >= final["threshold"]), f1_expected_rule=f1_score(y, a.q1 >= cut), rule_cut=cut, flags_now=int((a.q0 >= M["a_meta"]["threshold"]).sum()), flags_new=int((a.q1 >= final["threshold"]).sum())))
    allr.append(a.assign(case=name)); print(rows[-1], flush=True)
t = pd.DataFrame(rows).set_index("case"); t.loc["mean"] = t.mean(); print(t.round(4).to_string())
A = pd.concat(allr); A.to_parquet(S / "backtest_rows.parquet"); y = A.trip.astype(int).values; key = A.case + A.window_id.astype(str)
b = boot_auc(y, A.q0.values, A.q1.values, key); print("all 40 days pooled: AUC now %.4f new %.4f" % (roc_auc_score(y, A.q0), roc_auc_score(y, A.q1)), "change %+.4f [%+.4f, %+.4f] P(>0) %.3f" % b)
