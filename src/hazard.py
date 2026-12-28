"""Compact trip hazard model: ridge logistic regression per feeder-hour, about 50 numbers.

What the training data shows (see RESULT.md):
  - a trip raises the feeder's hazard about 2.5 times for a flat 48-hour window that ends sharply
  - load / capacity matters only above about 0.7, then steeply
  - storm hours (wind above 35 km/h), heavy rain and extreme heat multiply the hazard
  - feeders differ a lot for reasons no static column explains (ridge effect per feeder)

Training rows know the full past, including trips earlier on the same day. For a target day we only know
trips up to midnight, so day_probs() carries the chance that a first trip has already happened that day."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.optimize import minimize

WINDOW = 48
KNOTS = [0.65, 0.75, 0.85, 0.95]
DAY = ["window_id", "date", "feeder_id"]
FEEDERS = [f"F{i:02d}" for i in range(1, 41)]
SD_FEEDER, SD_OTHER = 0.7, 2.0          # prior spread of the feeder effects / of the other effects


def last_trip_hours(h: pd.DataFrame, trips: pd.DataFrame, same_day: bool) -> np.ndarray:
    """Whole clock hours from the hour of the last trip to each row's hour (999 = none).
    same_day=False: only trips before midnight of the target day count."""
    win = "window_id" in trips.columns
    t = trips.assign(hr=trips["trip_time"].dt.floor("h"))
    tt = h["date"].values.astype("datetime64[h]") + h["hour"].values.astype("timedelta64[h]")
    lim = tt if same_day else h["date"].values.astype("datetime64[h]")
    out = np.full(len(h), 999.0)
    by = ["window_id", "feeder_id"] if win else "feeder_id"
    ev = {k: np.sort(g["hr"].values.astype("datetime64[h]")) for k, g in t.groupby(by)}
    for k, ix in h.groupby(by).indices.items():
        e = ev.get(k)
        if e is None:
            continue
        j = np.searchsorted(e, lim[ix], side="left")            # events strictly before the limit hour
        ok = j > 0
        out[ix[ok]] = (tt[ix][ok] - e[j[ok] - 1]).astype(float)
    return out


def base_matrix(h: pd.DataFrame, opts=()) -> pd.DataFrame:
    """Everything except the trip state."""
    x = {f: (h["feeder_id"] == f).astype(float).values for f in FEEDERS}
    r = (h["pred_oof"] / h["capacity"]).fillna(0).clip(0, 1.15).values
    for k in KNOTS:
        x[f"load_{k}"] = np.clip(r - k, 0, None) * 5
    x["noload"] = h["pred_oof"].isna().astype(float).values     # F12 before Feb 2026: do not blame the feeder for it
    x["storm"] = (h["w_wind_kmh"] > 35).astype(float).values
    x["rain"] = np.clip(h["w_rain_mm"].fillna(0).values, 0, 8) / 8
    x["heat"] = ndtr((h["w_temp_c"].fillna(25).values - 41) / 0.8)
    if "pickup" in opts:            # back from shedding: demand is 12% higher, so near capacity it matters
        s = h.sort_values(DAY + ["hour"])
        prev = s.groupby(DAY)["shed_frac_h"].shift(1).fillna(0).reindex(h.index).values
        x["pickup"] = prev * (r > 0.65)
    if "pickup2" in opts:           # same idea, by size: extra load above the knee if the feeder comes back 24% higher
        s = h.sort_values(DAY + ["hour"])
        prev = s.groupby(DAY)["shed_frac_h"].shift(1).fillna(0).reindex(h.index).values
        knee = lambda v: np.clip(v - 0.72, 0, 0.35) * 5
        x["pickup2"] = prev * (knee(1.24 * r) - knee(r))
    if "shednow" in opts:           # an hour that is shed cannot trip
        x["shednow"] = h["shed_frac_h"].fillna(0).values
    if "season" in opts:
        x["summer"] = h["date"].dt.month.isin([5, 6, 7]).astype(float).values
    if "holiday" in opts:
        x["holiday"] = h["holiday"].astype(float).values
    if "night" in opts:
        x["night"] = (h["hour"] <= 2).astype(float).values
    if "loadlow" in opts:
        x["loadlow"] = np.clip(r, 0, .65)
    return pd.DataFrame(x, index=h.index)


def fit(h: pd.DataFrame, trips: pd.DataFrame, opts=(), sd_f=SD_FEEDER, y="yh") -> dict:
    X = base_matrix(h, opts)
    s = last_trip_hours(h, trips, same_day=True)
    X["excited"], X["down"] = (s < WINDOW).astype(float), (s <= 1).astype(float)
    cols, A, t = list(X.columns), X.values, h[y].values.astype(float)
    pen = np.array([1 / sd_f ** 2 if c in FEEDERS else 1 / SD_OTHER ** 2 for c in cols])

    def f(w):
        z = A @ w[1:] + w[0]
        p = expit(z)
        return (np.logaddexp(0, z).sum() - t @ z + 0.5 * pen @ w[1:] ** 2,
                np.r_[(p - t).sum(), A.T @ (p - t) + pen * w[1:]])

    w0 = np.zeros(len(cols) + 1)
    w0[0] = np.log(t.mean() / (1 - t.mean()))
    w = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return dict(intercept=float(w[0]), coef={c: float(v) for c, v in zip(cols, w[1:])}, opts=list(opts))


def hour_state(h: pd.DataFrame, trips: pd.DataFrame, m: dict):
    """(p0, p1, known): hazard without / with a recent trip, and whether a trip before midnight covers the hour."""
    X = base_matrix(h, m["opts"])
    z = m["intercept"] + X.values @ np.array([m["coef"][c] for c in X.columns])
    known = last_trip_hours(h, trips, same_day=False) < WINDOW
    return expit(z), expit(z + m["coef"]["excited"]), known


def day_probs(h: pd.DataFrame, p0, p1, known) -> pd.DataFrame:
    """Block probability of at least one trip start. a = chance that a trip earlier the same day has
    already opened the 48-hour window. Also returns the expected hour hazard before each block."""
    key = [k for k in DAY if k in h.columns]
    o = h[key + ["hour"]].assign(p0=p0, p1=p1, lo=np.where(known, p1, p0)).sort_values(key + ["hour"])
    n = len(o) // 24
    assert len(o) == n * 24 and (o["hour"].values.reshape(n, 24) == np.arange(24)).all(), "need 24 hours per feeder-day"
    lo, hi = o["lo"].values.reshape(n, 24), o["p1"].values.reshape(n, 24)
    a, rows = np.zeros(n), []
    first = o.iloc[::24][key].reset_index(drop=True)
    for b in range(4):
        s = slice(6 * b, 6 * b + 6)
        none_lo, none_hi = np.prod(1 - lo[:, s], 1), np.prod(1 - hi[:, s], 1)
        rows.append(first.assign(block=b, p_haz=1 - ((1 - a) * none_lo + a * none_hi)))
        a = a + (1 - a) * (1 - none_lo)
    return pd.concat(rows, ignore_index=True)


def predict(h, trips, m) -> pd.DataFrame:
    return day_probs(h, *hour_state(h, trips, m))
