"""The pipeline must run on any test-style folder. Each case changes a small copy of the real test
folder (2 windows) in one way that a new folder could differ. Run: python -m pytest -q tests/test_pipeline.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import predict  # noqa: E402

RAW = ROOT / "dataset" / "raw" / "test"
FILES = list(predict.REQUIRED)
MODELS = {"sub4": ROOT / "models", "v5": ROOT / "experiments" / "v5" / "models"}


@pytest.fixture(scope="session", params=list(MODELS), autouse=True)
def models(request):
    """Every test runs with Submission #4 and with version 5."""
    predict.MODELS = MODELS[request.param]
    yield request.param
    predict.MODELS = MODELS["sub4"]


@pytest.fixture(scope="session")
def raw():
    out = {}
    for f in FILES:
        d = pd.read_csv(RAW / f)
        out[f] = d[d["window_id"] < 2]
    return out


def run(raw, tmp_path, change=None):
    d = {f: x.copy() for f, x in raw.items()}
    if change:
        change(d)
    folder = tmp_path / "test"
    folder.mkdir()
    for f, x in d.items():
        x.to_csv(folder / f, index=False)
    return d, predict.run(folder, None, log=lambda m: None)


def check(d, r):
    a, b, c = r["sub_a"], r["sub_b"], r["sub_c"]
    assert sorted(a["row_id"]) == sorted(d["task_a_rows.csv"]["row_id"])
    assert sorted(b["row_id"]) == sorted(c["row_id"]) == sorted(d["task_b_rows.csv"]["row_id"])
    assert a.notna().all().all() and b.notna().all().all() and c.notna().all().all()
    det = r["detail"]
    assert det.loc[det["critical"] == 1, "shed"].sum() == 0


@pytest.fixture(scope="session")
def plain(raw, models, tmp_path_factory):
    d, r = run(raw, tmp_path_factory.mktemp("plain"))
    check(d, r)
    return r


def test_two_windows_with_the_same_target_day(raw, tmp_path):
    def alone(d):
        for f, x in d.items():
            d[f] = x[x["window_id"] == 0]

    def twice(d):
        alone(d)
        for f, one in d.items():
            two = one.assign(window_id=1)
            if "row_id" in two:
                two["row_id"] += one["row_id"].max() + 1
            d[f] = pd.concat([one, two])
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    want = run(raw, tmp_path / "a", alone)[1]
    d, r = run(raw, tmp_path / "b", twice)
    check(d, r)
    for w in (0, 1):                                    # same data, so the same answer as on its own
        for table, col in [("risk", "trip_prob"), ("detail", "demand_mw")]:
            np.testing.assert_allclose(r[table].query("window_id == @w")[col].values, want[table][col].values, atol=1e-9)


@pytest.mark.parametrize("name", ["trip_log.csv", "shedding_log.csv"])
def test_empty_log(raw, tmp_path, name):
    def change(d):
        d[name] = d[name].iloc[:0]
    check(*run(raw, tmp_path, change))


def test_optional_columns_missing(raw, tmp_path, plain):
    def change(d):
        d["trip_log.csv"] = d["trip_log.csv"].drop(columns="cause")
        d["shedding_log.csv"] = d["shedding_log.csv"].drop(columns="type")
    d, r = run(raw, tmp_path, change)
    check(d, r)
    pd.testing.assert_frame_equal(r["sub_a"], plain["sub_a"])
    pd.testing.assert_frame_equal(r["sub_c"], plain["sub_c"])


def test_text_window_ids(raw, tmp_path, plain):
    def change(d):
        for f in d:
            d[f]["window_id"] = "day-" + d[f]["window_id"].astype(str)
    d, r = run(raw, tmp_path, change)
    check(d, r)
    pd.testing.assert_frame_equal(r["sub_b"], plain["sub_b"])


def test_missing_supply_hours_are_reported(raw, tmp_path, plain):
    assert plain["info"]["warnings"] == []

    def change(d):
        s = d["station_supply.csv"]
        d["station_supply.csv"] = s[~((s["window_id"] == 0) & (s["grid_station"] == "GS1") & (s["hour"] >= 12))]
    d, r = run(raw, tmp_path, change)
    check(d, r)
    assert len(r["info"]["warnings"]) == 1 and "GS1, window 0" in r["info"]["warnings"][0]


def test_one_station_folder(raw, tmp_path):
    """Fewer feeders than in training: only the feeders of GS3."""
    ids = set(pd.read_csv(RAW.parent / "feeders.csv").query("grid_station == 'GS3'")["feeder_id"])

    def change(d):
        for f in d:
            if "feeder_id" in d[f]:
                d[f] = d[f][d[f]["feeder_id"].isin(ids)]
    d, r = run(raw, tmp_path, change)
    check(d, r)
    assert (r["sub_b"]["demand_mw"] > 0).all()


def test_feeder_with_no_meter_rows_still_gets_a_forecast(raw, tmp_path):
    def change(d):
        m = d["meter_readings.csv"]
        d["meter_readings.csv"] = m[~((m["feeder_id"] == "F03") & (m["window_id"] == 0))]
    d, r = run(raw, tmp_path, change)
    check(d, r)
    assert (r["detail"].query("window_id == 0 and feeder_id == 'F03'")["demand_mw"] > 0).all()


def test_incomplete_hours_are_refused_with_a_clear_message(raw, tmp_path):
    def change(d):
        d["task_b_rows.csv"] = d["task_b_rows.csv"].iloc[1:]
    with pytest.raises(ValueError, match="hours 0 to 23"):
        run(raw, tmp_path, change)


def test_outlook(plain):
    h, d = plain["outlook_hours"], plain["outlook_days"]
    assert len(h) == 2 * 5 * 24 and len(d) == 2 * 5
    assert h["p_overload"].between(0, 1).all() and (h["demand_lo"] <= h["demand_hi"]).all()
    np.testing.assert_allclose(h["p_overload"].sum(), d["overload_hours"].sum())
