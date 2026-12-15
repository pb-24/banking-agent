import pytest

from agents.query import extract_ticket_id, handle_query


@pytest.mark.parametrize("msg,expected", [
    ("Could you check the status of ticket 650932?", "650932"),
    ("ticket #412873 please", "412873"),
    ("Any news on 771045", "771045"),
    ("Status of ticket 1234567?", None),        # 7 digits is not a ticket
    ("Status of ticket 12345?", None),          # 5 digits is not a ticket
    ("What's the status of my ticket?", None),
])
def test_regex_extraction(msg, expected):
    assert extract_ticket_id(msg, llm=None)["ticket_id"] == expected


def test_llm_fallback_for_spaced_number(mock_llm):
    out = extract_ticket_id("check ticket 650 932", llm=mock_llm)
    assert out == {**out, "ticket_id": "650932", "method": "llm"}


def test_query_found(db_path, mock_llm):
    out = handle_query("Could you check the status of ticket 650932?", mock_llm, db_path)
    assert out["response"] == "Your ticket #650932 is currently marked as: Resolved."


def test_query_not_found(db_path, mock_llm):
    out = handle_query("status of ticket 111111", mock_llm, db_path)
    assert "couldn't find" in out["response"] and out["ticket_found"] is False


def test_query_missing_number(db_path, mock_llm):
    out = handle_query("what's the status of my ticket?", mock_llm, db_path)
    assert "6-digit ticket number" in out["response"]


# ---------------------------------------------------------------- status follow-up line

from langchain_core.messages import AIMessage  # noqa: E402

from agents.query import status_followup  # noqa: E402


class _Says:
    def __init__(self, text):
        self.text = text

    def invoke(self, messages):
        return AIMessage(content=self.text)


def test_query_followup_added_after_required_sentence(db_path, mock_llm):
    out = handle_query("Ticket 538210 is taking forever", mock_llm, db_path, response_llm=mock_llm)
    required = "Your ticket #538210 is currently marked as: Open."
    assert out["response"].startswith(required + " ")
    assert len(out["response"]) > len(required)


def test_query_without_response_llm_is_template_only(db_path, mock_llm):
    out = handle_query("ticket 538210", mock_llm, db_path)
    assert out["response"] == "Your ticket #538210 is currently marked as: Open."


def test_followup_guardrail_drops_numbers():
    assert status_followup("x", "Open", _Says("We'll fix it within 48 hours."))["line"] == ""


def test_followup_guardrail_drops_contradicting_status():
    assert status_followup("x", "Open", _Says("Good news, it is now resolved!"))["line"] == ""


def test_followup_guardrail_keeps_good_line():
    line = "Sorry for the wait; our team is working on it."
    assert status_followup("x", "Open", _Says(line))["line"] == line


class _Boom:
    def invoke(self, messages):
        raise RuntimeError("API down")


def test_followup_llm_failure_keeps_status_reply(db_path, mock_llm):
    out = handle_query("ticket 538210", mock_llm, db_path, response_llm=_Boom())
    assert out["response"] == "Your ticket #538210 is currently marked as: Open."


# ---------------------------------------------------------------- customer lookup (no ticket number)

from db import database as _db  # noqa: E402


def test_lookup_lists_customers_open_tickets(db_path, mock_llm):
    new_id = _db.create_ticket("Paul Burke", "Card blocked", db_path)
    out = handle_query("Do I have any open tickets?", mock_llm, db_path, customer_name="paul burke")
    assert out["extraction_method"] == "customer_lookup"
    assert f"Your ticket #{new_id} is currently marked as: Open." in out["response"]
    assert "Your ticket #623847 is currently marked as: In Progress." in out["response"]
    assert "650932" not in out["response"]  # someone else's ticket


def test_lookup_no_open_tickets_reports_latest(db_path, mock_llm):
    out = handle_query("What tickets do I have?", mock_llm, db_path, customer_name="Emily Chen")
    assert out["response"] == ("You don't have any open tickets right now. "
                               "Your most recent ticket #209384 is currently marked as: Resolved.")


def test_lookup_unknown_customer(db_path, mock_llm):
    out = handle_query("Do I have any open tickets?", mock_llm, db_path, customer_name="Zoe Patel")
    assert out["response"].startswith("We couldn't find any tickets under your name.")


def test_malformed_number_asks_for_valid_one_instead_of_lookup(db_path, mock_llm):
    out = handle_query("Status of ticket 12345?", mock_llm, db_path, customer_name="Paul Burke")
    assert "6-digit ticket number" in out["response"]


def test_lookup_caps_listed_tickets(db_path, mock_llm):
    for i in range(7):
        _db.create_ticket("Busy Customer", f"issue {i}", db_path)
    out = handle_query("any open tickets?", mock_llm, db_path, customer_name="Busy Customer")
    assert out["response"].count("is currently marked as") == 5
    assert "You have 2 more open tickets" in out["response"]
