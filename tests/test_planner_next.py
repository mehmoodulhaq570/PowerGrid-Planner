"""The whole-day planner: its cost is the replay cost, it is repeatable, and it is a drop-in.
Run: python -m pytest -q tests/test_planner_next.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from planner_next import ErrorPool, Station, plan_all_risk, plan_station_next  # noqa: E402
from planner_risk import ResidPool, plan_outlook  # noqa: E402
from replay import replay_station  # noqa: E402

W, C = np.array([1.0, 1.0, 1.5, 2.0, 3.0, 10.0]), np.array([0, 0, 0, 0, 0, 1])


def make(seed=0, S=30):
    rng = np.random.default_rng(seed)
    P = rng.uniform(1, 6, (6, 1)) * (1 + 0.5 * np.sin(np.arange(24) / 24 * 6.3 - 2.5))
    return P, P.sum(0) * rng.uniform(0.8, 1.2, 24), rng.normal(0, 0.3, (S, 6, 24)), np.full(S, 1 / S), rng


def test_cost_equals_replay():
    P, A, E, q, rng = make()
    D = np.clip(P + E, 0, None)
    st = Station(D, q, A, W, C)
    for p in (0.1, 0.3, 0.7):
        s = (rng.random(P.shape) < p).astype(int)
        s[C == 1] = 0
        assert abs(st.cost(s) - np.mean([replay_station(d, s, A, W, C) for d in D])) < 0.05


def test_search_reports_the_true_cost_and_is_repeatable():
    P, A, E, q, _ = make(1)
    s, v = plan_station_next(P, A, W, C, E, q)
    s2, v2 = plan_station_next(P, A, W, C, E, q)
    assert (s == s2).all() and v == v2
    assert s[C == 1].sum() == 0
    D = np.clip(P + E, 0, None)
    assert abs(v - np.mean([replay_station(d, s, A, W, C) for d in D])) < 0.05
    st = Station(D, q, A, W, C)                       # no single flip makes it better
    for f in range(5):
        for h in range(24):
            t = s.copy()
            t[f, h] ^= 1
            assert st.cost(t) >= v - 0.01


def test_drop_in():
    rng = np.random.default_rng(3)
    days = pd.date_range("2025-01-01", periods=40)
    pool = pd.DataFrame([(d, f"F0{f}", h, rng.normal(0, 0.3)) for d in days for f in range(6) for h in range(24)],
                        columns=["date", "feeder_id", "hour", "resid"])
    P, A, *_ = make(4)
    df = pd.DataFrame([dict(row_id=i * 24 + h, window_id=0, grid_station="GS1", feeder_id=f"F0{i}", hour=h, date="2026-07-08",
                            priority_weight=W[i], critical=C[i], available_mw=A[h] if h != 3 else np.nan, demand_mw=P[i, h])
                       for i in range(6) for h in range(24)]).sample(frac=1, random_state=0)
    a = plan_all_risk(df, ResidPool(pool), S=40, seed=0, local_search=False)
    b = plan_all_risk(df, pool)
    c = plan_all_risk(df, ErrorPool(pool.assign(pred=2.0)))
    assert (a["shed"].values == b["shed"].values).all() and len(c) == len(df)
    for r in (a, b, c):
        assert r["shed"].isin([0, 1]).all() and r.loc[r.critical == 1, "shed"].sum() == 0
        assert r.loc[r.hour == 3, "shed"].sum() <= 5
    hours, _ = plan_outlook(c, ErrorPool(pool.assign(pred=2.0)))      # the app's outlook works with the new pool
    assert len(hours) == 24
