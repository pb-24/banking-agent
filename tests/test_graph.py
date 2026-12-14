"""End-to-end routing tests with the MockLLM (no API calls)."""
import re

from langchain_core.messages import AIMessage

from agents.llm import MockLLM
from db import database
from graph import build_graph, SupportAgent


def run(graph, msg, name="Test User"):
    import time
    return graph.invoke({"message": msg, "customer_name": name, "agent_path": [],
                         "trace": [], "error": None, "started_at": time.perf_counter()})


def test_example_1_positive(db_path):
    g = build_graph(MockLLM(), MockLLM(), db_path)
    r = run(g, "Thanks for sorting out my net banking login issue.", "Priya")
    assert r["classification"] == "positive_feedback"
    assert r["agent_path"] == ["classifier", "positive_feedback_handler", "logger"]
    assert r["response"].startswith("Thank you for your kind words, Priya!")


def test_example_2_negative_creates_ticket(db_path):
    g = build_graph(MockLLM(), MockLLM(), db_path)
    before = len(database.list_tickets(db_path))
    r = run(g, "My debit card replacement still hasn't arrived.")
    assert r["classification"] == "negative_feedback"
    assert re.fullmatch(r"\d{6}", r["ticket_id"])
    assert f"A new ticket #{r['ticket_id']} has been generated" in r["response"]
    assert len(database.list_tickets(db_path)) == before + 1
    assert database.get_ticket(r["ticket_id"], db_path)["status"] == "Open"


def test_example_3_query(db_path):
    g = build_graph(MockLLM(), MockLLM(), db_path)
    r = run(g, "Could you check the status of ticket 650932?")
    assert r["classification"] == "query"
    assert r["response"].startswith("Your ticket #650932 is currently marked as: Resolved.")


def test_every_run_is_logged_with_trace(db_path):
    g = build_graph(MockLLM(), MockLLM(), db_path)
    run(g, "Could you check the status of ticket 650932?")
    logs = database.get_logs(db_path=db_path)
    assert len(logs) == 1
    assert logs[0]["success"] == 1
    assert logs[0]["agent_path"] == "classifier -> query_handler"
    assert '"agent": "classifier"' in logs[0]["trace_json"]


class _BrokenClassifier(MockLLM):
    def with_structured_output(self, schema):
        raise RuntimeError("API down")


def test_classifier_failure_is_graceful_and_logged(db_path):
    g = build_graph(_BrokenClassifier(), MockLLM(), db_path)
    r = run(g, "hello")
    assert "something went wrong" in r["response"]
    assert database.get_logs(db_path=db_path)[0]["success"] == 0


class _OffFormatLLM(MockLLM):
    def invoke(self, messages):
        return AIMessage(content="Cheers mate, glad we could help! Your ticket 123456 is done.")


def test_positive_format_guardrail(db_path):
    g = build_graph(MockLLM(), _OffFormatLLM(), db_path)
    r = run(g, "Thanks, great service!", "Ana")
    assert r["response"] == "Thank you for your kind words, Ana! We're delighted to assist you."


def test_negative_strips_hallucinated_numbers(db_path):
    g = build_graph(MockLLM(), _OffFormatLLM(), db_path)
    r = run(g, "My card was charged twice and nobody has fixed it.")
    assert "123456" not in r["response"]
    assert r["response"].startswith("We apologize for the inconvenience. A new ticket #")


def test_support_agent_wrapper(db_path):
    agent = SupportAgent(use_mock=True, db_path=db_path)
    assert agent.run("status of 412873?")["response"].startswith(
        "Your ticket #412873 is currently marked as: In Progress.")
