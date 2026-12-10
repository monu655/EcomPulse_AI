"""End-to-end UI smoke test with Streamlit's AppTest (uses the real project database)."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from ecompulse import db

pytestmark = pytest.mark.skipif(not db.db_exists(), reason="project database not built")
PAGES = ["Executive Dashboard", "Customer Analytics", "Product & Sales", "Marketing", "AI Assistant", "Predictive Analytics", "Data & EDA", "Reports & Exports", "Docs & Methods"]
APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def at():
    a = AppTest.from_file(APP, default_timeout=300)
    a.run()
    return a


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_errors(at, page):
    at.radio(key="nav").set_value(page).run()
    assert not at.exception and not at.error


def test_filters_update_kpis(at):
    at.radio(key="nav").set_value("Executive Dashboard").run()

    def rev():
        return [m for m in at.markdown if "Total revenue" in m.value][0].value
    before = rev()
    at.multiselect(key="f_cat").set_value(["Notebooks & Paper"]).run()
    assert not at.exception and rev() != before
    at.selectbox(key="preset").set_value("Last 30 days").run()
    assert not at.exception
    at.multiselect(key="f_cat").set_value(["Notebooks & Paper"])
    at.multiselect(key="f_reg").set_value(["Unknown"])
    at.multiselect(key="f_type").set_value(["School"])
    at.run()
    assert not at.exception   # empty or tiny selections must not crash
    at.selectbox(key="preset").set_value("Custom").run()
    assert not at.exception


def test_assistant_answers_question(at):
    at.multiselect(key="f_cat").set_value([])
    at.multiselect(key="f_reg").set_value([])
    at.multiselect(key="f_type").set_value([])
    at.selectbox(key="preset").set_value("Last 90 days")
    at.run()
    at.radio(key="nav").set_value("AI Assistant").run()
    at.button(key="sugg_3").click().run()
    assert not at.exception and not at.error
    assert any("highest revenue" in m.value for m in at.markdown)
