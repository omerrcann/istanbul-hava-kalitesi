"""Smoke test: every tab of the dashboard renders on the committed data, for both pollutants."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "streamlit_app.py"


@pytest.mark.parametrize("pollutant", ["pm10", "no2"])
def test_dashboard_renders(pollutant):
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, at.exception
    at.sidebar.radio[0].set_value(pollutant).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 6
    assert at.metric[0].value  # headline number is filled in
