"""Is the test complaints snapshot 'yesterday only' (honest) or does it behave like the leaky train value?

Train: how strongly do complaints on day d follow trips on day d (leak) vs trips on day d-1?
Test:  how strongly does the target-day snapshot follow trips on the last history day (d-1)?
If test follows d-1 as strongly as train follows d, the snapshot is honest (= yesterday's complaints).
"""
import numpy as np
import pandas as pd

R = "dataset/raw"
a = pd.read_csv(f"{R}/train/task_a_labels.csv", parse_dates=["date"])
print("train: feeder-days with different complaints across blocks:",
      round((a.groupby(["feeder_id", "date"])["complaints_24h"].nunique() > 1).mean(), 3))
day = a.groupby(["feeder_id", "date"]).agg(c=("complaints_24h", "mean"), trips=("trip", "sum")).reset_index()
day = day.sort_values(["feeder_id", "date"])
day["trips_prev"] = day.groupby("feeder_id")["trips"].shift(1)
day["c_prev"] = day.groupby("feeder_id")["c"].shift(1)
d = day.dropna()
print("train corr(complaints d, trips d)   :", round(d["c"].corr(d["trips"]), 3))
print("train corr(complaints d, trips d-1) :", round(d["c"].corr(d["trips_prev"]), 3))
print("train corr(complaints d-1, trips d) :", round(d["c_prev"].corr(d["trips"]), 3))
jo = d[d["date"].dt.month.isin([7, 8, 9, 10])]
print("train Jul-Oct complaints mean:", round(jo["c"].mean(), 2), "| all:", round(d["c"].mean(), 2))
print("train mean complaints when trips d>0 / =0:", round(d.loc[d.trips > 0, "c"].mean(), 2), round(d.loc[d.trips == 0, "c"].mean(), 2))
print("train mean complaints when trips d-1>0 / =0:", round(d.loc[d.trips_prev > 0, "c"].mean(), 2), round(d.loc[d.trips_prev == 0, "c"].mean(), 2))

# test: snapshot vs trips on the last history day
t = pd.read_csv(f"{R}/test/task_a_rows.csv", parse_dates=["date"])
snap = t.groupby(["window_id", "feeder_id", "date"])["complaints_24h"].first().rename("c").reset_index()
tl = pd.read_csv(f"{R}/test/trip_log.csv")
print("test trip_log columns:", tl.columns.tolist())
tcol = [c for c in tl.columns if "time" in c or "start" in c or c == "date"][0]
tl["ts"] = pd.to_datetime(tl[tcol])
tl["day"] = tl["ts"].dt.normalize()
snap["prev"] = snap["date"] - pd.Timedelta(days=1)
cnt = tl.groupby(["window_id", "feeder_id", "day"]).size().rename("trips_prev").reset_index() if "window_id" in tl else \
      tl.groupby(["feeder_id", "day"]).size().rename("trips_prev").reset_index()
keys = ["window_id", "feeder_id"] if "window_id" in tl else ["feeder_id"]
s = snap.merge(cnt, left_on=keys + ["prev"], right_on=keys + ["day"], how="left").fillna({"trips_prev": 0})
print("test corr(snapshot, trips d-1)      :", round(s["c"].corr(s["trips_prev"]), 3))
print("test mean snapshot when trips d-1>0 / =0:", round(s.loc[s.trips_prev > 0, "c"].mean(), 2),
      round(s.loc[s.trips_prev == 0, "c"].mean(), 2), "| share d-1 trip:", round((s.trips_prev > 0).mean(), 3))
