"""Headless UI tests with Streamlit's AppTest (mock LLM, temporary database)."""
from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")

import config  # noqa: E402
from db import database  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(db_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", db_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # forces mock mode by default
    at = st_testing.AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_loads_all_tabs(app):
    assert [t.label for t in app.tabs] == ["💬 Chat", "🧪 Test Scenarios", "🎫 Tickets", "📜 Logs", "📊 Evaluation"]
    assert app.sidebar.toggle[0].value is True  # mock mode without a key


def test_chat_negative_feedback_creates_ticket(app, db_path):
    before = len(database.list_tickets(db_path))
    app.text_area[0].input("My debit card replacement still hasn't arrived.")
    app.button(key="FormSubmitter:chat_form-Send").click().run()
    assert not app.exception, app.exception
    assert len(database.list_tickets(db_path)) == before + 1
    assert any("A new ticket #" in m.value for m in app.markdown)
    assert database.get_logs(db_path=db_path)[0]["classification"] == "negative_feedback"


def test_feedback_button_saves_rating(app, db_path):
    app.text_area[0].input("Could you check the status of ticket 650932?")
    app.button(key="FormSubmitter:chat_form-Send").click().run()
    app.button(key="down_chat_1").click().run()
    assert not app.exception, app.exception
    fb = database.get_feedback(db_path)
    assert len(fb) == 1 and fb[0]["rating"] == -1 and "650932" in fb[0]["message"]


def test_run_all_scenarios(app):
    app.button[[b.label for b in app.button].index("▶ Run all scenarios")].click().run()
    assert not app.exception, app.exception
    assert any(m.label == "Scenarios passed" for m in app.metric)


def test_ticket_status_update(app, db_path):
    form_buttons = [b for b in app.button if b.label == "Update"]
    assert form_buttons
    # pick ticket 538210 and set it to Resolved
    ticket_box = next(s for s in app.selectbox if s.label == "Ticket")
    status_box = next(s for s in app.selectbox if s.label == "New status")
    ticket_box.select("538210")
    status_box.select("Resolved")
    form_buttons[0].click().run()
    assert not app.exception, app.exception
    assert database.get_ticket("538210", db_path)["status"] == "Resolved"
