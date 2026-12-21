"""Test dashboard: các trang phải render được, không có exception."""
from __future__ import annotations

from streamlit.testing.v1 import AppTest

from app.service import ROOT


#@ Trang tổng quan render đủ 4 chỉ số
def test_overview_renders() -> None:
    page: AppTest = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=60).run()
    assert not page.exception
    assert len(page.metric) == 4


#@ Tra cứu theo id có sẵn, và id không tồn tại phải báo lỗi thân thiện
def test_lookup_renders() -> None:
    source: str = "import app.dashboard as d\nd.lookup_page()"
    page: AppTest = AppTest.from_string(source, default_timeout=60).run()
    assert not page.exception
    assert "Quiet Mainstream" in page.subheader[0].value
    page.number_input[0].set_value(1).run()
    assert not page.exception
    assert "Không tìm thấy" in page.error[0].value


#@ Trang monitoring render được từng batch
def test_monitoring_renders() -> None:
    source: str = "import app.dashboard as d\nd.monitoring_page()"
    page: AppTest = AppTest.from_string(source, default_timeout=60).run()
    assert not page.exception
    for option in page.selectbox[0].options:
        page.selectbox[0].select(option)
        assert not page.run().exception
