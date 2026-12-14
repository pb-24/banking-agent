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
