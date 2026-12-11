"""Keep the presentation independent of raw data and each reveal tied to its sample."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from flyodor import data

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def content(app):
    return "\n".join(str(element.proto) for element in app.get("html"))


def test_recorded_presentation_and_reveal_work_without_loading_sensor_data(monkeypatch):
    def unexpected_load():
        raise AssertionError("The presentation must not load raw sensor batches")

    monkeypatch.setattr(data, "load_all", unexpected_load)
    app = AppTest.from_file(str(APP)).run(timeout=40)
    assert not app.exception
    page = content(app)
    assert all(text in page for text in ("Can a fly-inspired model", "0.2185", "0.5356", "0.547",
                                         "50.9%", "29.6 kB", "106.6 kB"))
    assert "Acetone · Familiar" not in page

    app.toggle[0].set_value(True).run(timeout=40)
    assert not app.exception
    assert "Acetone · Familiar" in content(app)

    app.radio[0].set_value(1).run(timeout=40)
    assert not app.exception
    assert app.toggle[0].value is False
    assert "Ammonia · Unfamiliar" not in content(app)
    assert "0.6106" in content(app)

    app.radio[0].set_value(2).run(timeout=40)
    app.toggle[0].set_value(True).run(timeout=40)
    assert not app.exception
    assert all(text in content(app) for text in ("0.2450", "Ammonia · Unfamiliar", "Missed unfamiliar gas"))
