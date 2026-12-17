"""Smoke tests for the Streamlit dashboard.

Each page is rendered headless with Streamlit's AppTest. Tabs render all their content, so this loads every
dataset and saved model and runs every chart and prediction widget at its default values.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "app.py")
PAGES = ["Overview", "Fares", "Bookings", "Segments", "About"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["page"] = page
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.main) > 0
