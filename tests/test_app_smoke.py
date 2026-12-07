"""Headless Streamlit smoke test using `streamlit.testing.v1.AppTest`."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_streamlit_app_headless_smoke() -> None:
    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert any("IntelliAssist AI" in t.value for t in at.title)

    # Load sample documents via sidebar button and verify indexing completes cleanly
    load_btn = next(b for b in at.sidebar.button if b.label == "Load Sample Docs")
    load_btn.click().run()
    assert not at.exception
    assert len(at.session_state["documents"]) == 3
    assert len(at.session_state["chunks"]) > 0
