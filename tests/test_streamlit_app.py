"""Headless AppTest verification for the Streamlit ML & LTR workbench."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_streamlit_workbench_renders_all_tabs_without_errors() -> None:
    at = AppTest.from_file("streamlit_app.py", default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 1
