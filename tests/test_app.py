"""The app runs the saved models from a click and shows every view without an error.
Run: python -m pytest -q tests/test_app.py"""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["models", "submissions/sub4/models"])
def models(request, monkeypatch):
    monkeypatch.setenv("FEEDER24_MODELS", str(ROOT / request.param))


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("in") / "test"
    out.mkdir()
    for f in (ROOT / "dataset" / "raw" / "test").glob("*.csv"):
        d = pd.read_csv(f)
        (d[d["window_id"] < 2] if "window_id" in d else d).to_csv(out / f.name, index=False)
    return out


def text(at):
    return " ".join(m.value for m in at.markdown)


def click(at, label):
    next(b for b in at.button if b.label == label).click().run(timeout=200)


def test_run_and_every_view(folder, models):
    at = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=200).run()
    at.text_input[0].set_value(str(folder)).run()
    click(at, "Run the plan")
    assert not at.exception
    assert "Who has power" in text(at)
    assert at.session_state.res["info"]["windows"] == 2

    click(at, "Open GS4")
    assert not at.exception and at.session_state.tab == "One station"
    assert "GS4, Wednesday 8 July" in text(at)

    at.selectbox(key="window").set_value(1).run()
    assert not at.exception and "GS4, Thursday 16 July" in text(at)
    at.toggle(key="dark").set_value(True).run()
    assert not at.exception


def test_bad_folder_says_what_is_wrong(tmp_path):
    at = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=200).run()
    at.text_input[0].set_value(str(tmp_path / "nothing")).run()
    click(at, "Run the plan")
    assert not at.exception and "There is no folder at" in text(at)
    at.text_input[0].set_value(str(tmp_path)).run()
    click(at, "Run the plan")
    assert not at.exception and "missing file: meter_readings.csv" in text(at)
