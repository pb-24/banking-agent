"""LangGraph wiring: Classifier -> (Positive | Negative | Query) handler -> Logger.

    START -> classify --(positive_feedback)--> positive_feedback_handler --\
                      --(negative_feedback)--> negative_feedback_handler ---> log -> END
                      --(query)------------->  query_handler -------------/

Every node appends an entry to `trace` (agent, prompt, output, latency, status),
which the log node persists to agent_logs for the Part 2 debug view.
"""
import operator
import time
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

import config
from agents.classifier import classify_message
from agents.feedback import handle_negative, handle_positive
from agents.query import handle_query
from db import database

FALLBACK_RESPONSE = (
    "Sorry, something went wrong while handling your request. "
    "Please try again, or contact our support line."
)

ROUTES = {
    "positive_feedback": "positive_feedback_handler",
    "negative_feedback": "negative_feedback_handler",
    "query": "query_handler",
}


class AgentState(TypedDict, total=False):
    # inputs
    message: str
    customer_name: Optional[str]
    # set by the classifier
    classification: Optional[str]
    confidence: Optional[float]
    # set by handlers
    response: Optional[str]
    ticket_id: Optional[str]
    db_action: Optional[str]
    # bookkeeping
    agent_path: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
    error: Optional[str]
    started_at: float
    log_id: Optional[int]


def _trace(agent: str, t0: float, status: str, **data) -> dict:
    return {"agent": agent, "status": status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1), **data}


def build_graph(classifier_llm, response_llm, db_path: Optional[str] = None):
    """Compile the graph. Pass real ChatOpenAI clients or MockLLM instances."""

    def classify(state: AgentState) -> dict:
        t0 = time.perf_counter()
        try:
            out = classify_message(state["message"], classifier_llm)
            c = out["result"]
            return {
                "classification": c.label,
                "confidence": c.confidence,
                "agent_path": ["classifier"],
                "trace": [_trace("classifier", t0, "success", prompt=out["prompt"],
                                 output={"label": c.label, "confidence": c.confidence, "reasoning": c.reasoning})],
            }
        except Exception as e:
            return {
                "classification": None,
                "error": f"classifier: {e}",
                "response": FALLBACK_RESPONSE,
                "agent_path": ["classifier"],
                "trace": [_trace("classifier", t0, "failure", error=str(e))],
            }

    def route(state: AgentState) -> str:
        return ROUTES.get(state.get("classification") or "", "log")

    def _handler_node(name: str, fn):
        def node(state: AgentState) -> dict:
            t0 = time.perf_counter()
            try:
                out = fn(state)
                return {
                    "response": out["response"],
                    "ticket_id": out.get("ticket_id"),
                    "db_action": out.get("db_action"),
                    "agent_path": [name],
                    "trace": [_trace(name, t0, "success", prompt=out.get("prompt"),
                                     output={k: v for k, v in out.items() if k != "prompt"})],
                }
            except Exception as e:
                return {
                    "response": FALLBACK_RESPONSE,
                    "error": f"{name}: {e}",
                    "agent_path": [name],
                    "trace": [_trace(name, t0, "failure", error=str(e))],
                }
        return node

    positive = _handler_node(
        "positive_feedback_handler",
        lambda s: handle_positive(s["message"], s.get("customer_name"), response_llm),
    )
    negative = _handler_node(
        "negative_feedback_handler",
        lambda s: handle_negative(s["message"], s.get("customer_name"), response_llm, db_path=db_path),
    )
    query = _handler_node(
        "query_handler",
        lambda s: handle_query(s["message"], classifier_llm, db_path=db_path, response_llm=response_llm,
                               customer_name=s.get("customer_name")),
    )

    def log(state: AgentState) -> dict:
        latency = round((time.perf_counter() - state["started_at"]) * 1000, 1)
        entry = {
            "customer_name": state.get("customer_name"),
            "message": state["message"],
            "classification": state.get("classification"),
            "confidence": state.get("confidence"),
            "agent_path": " -> ".join(state.get("agent_path", [])),
            "ticket_id": state.get("ticket_id"),
            "db_action": state.get("db_action"),
            "response": state.get("response"),
            "success": state.get("error") is None,
            "error": state.get("error"),
            "latency_ms": latency,
            "trace": state.get("trace", []),
        }
        try:
            log_id = database.log_interaction(entry, db_path=db_path)
        except Exception as e:  # logging must never break the user-facing reply
            return {"trace": [{"agent": "logger", "status": "failure", "error": str(e)}]}
        return {"agent_path": ["logger"], "log_id": log_id}

    g = StateGraph(AgentState)
    g.add_node("classify", classify)
    g.add_node("positive_feedback_handler", positive)
    g.add_node("negative_feedback_handler", negative)
    g.add_node("query_handler", query)
    g.add_node("log", log)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route, {**{v: v for v in ROUTES.values()}, "log": "log"})
    for node in ROUTES.values():
        g.add_edge(node, "log")
    g.add_edge("log", END)
    return g.compile()


class SupportAgent:
    """Convenience wrapper used by the CLI, tests and (later) Streamlit."""

    def __init__(self, use_mock: bool = False, db_path: Optional[str] = None):
        if use_mock:
            from agents.llm import MockLLM
            classifier_llm = response_llm = MockLLM()
        else:
            from agents.llm import get_llm
            classifier_llm = get_llm(config.CLASSIFIER_TEMPERATURE)
            response_llm = get_llm(config.RESPONSE_TEMPERATURE)
        self.db_path = db_path
        database.init_db(db_path)
        self.graph = build_graph(classifier_llm, response_llm, db_path=db_path)

    def run(self, message: str, customer_name: Optional[str] = None) -> AgentState:
        return self.graph.invoke({
            "message": message,
            "customer_name": customer_name,
            "agent_path": [],
            "trace": [],
            "error": None,
            "started_at": time.perf_counter(),
        })
