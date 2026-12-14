"""End-to-end Streamlit UI smoke test using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_demo_flow():
    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    # Click "Load Sample Madinah Data"
    demo_btns = [b for b in at.button if "Load Sample Madinah Data" in b.label]
    assert len(demo_btns) == 1
    demo_btns[0].click().run()
    assert not at.exception

    # Click "Run Reconciliation Analysis"
    run_btns = [b for b in at.button if "Run Reconciliation Analysis" in b.label]
    assert len(run_btns) == 1
    run_btns[0].click().run()
    assert not at.exception

    # Verify reconciliation result stored in session state and tabs rendered
    res = at.session_state["reconciliation_result"]
    assert res is not None
    assert res.kpis["total_unique_meters"] > 0
    assert len(at.tabs) == 5
