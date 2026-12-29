"""Dashboard tests: every page must render without an exception."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest

from app.service import ROOT


#@ The overview page shows its 4 figures
def test_overview_renders() -> None:
    page: AppTest = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    assert not page.exception
    assert len(page.metric) == 4


#@ Look up an existing id; an unknown id must give a friendly error
def test_lookup_renders() -> None:
    source: str = "import app.dashboard as d\nd.lookup_page()"
    page: AppTest = AppTest.from_string(source, default_timeout=60).run()
    assert not page.exception
    assert "Quiet Mainstream" in page.subheader[0].value
    page.number_input[0].set_value(1).run()
    assert not page.exception
    assert "not found" in page.error[0].value


#@ The monitoring page renders every batch
def test_monitoring_renders() -> None:
    source: str = "import app.dashboard as d\nd.monitoring_page()"
    page: AppTest = AppTest.from_string(source, default_timeout=60).run()
    assert not page.exception
    for option in page.selectbox[0].options:
        page.selectbox[0].select(option)
        assert not page.run().exception
