"""LLM factory plus a keyword-based MockLLM for offline runs and unit tests.

Every agent takes an `llm` argument, so the real ChatOpenAI and the mock are
interchangeable. The mock only implements what the agents use:
`.with_structured_output(Schema).invoke(messages)` and `.invoke(messages)`.
"""
import re

from langchain_core.messages import AIMessage, BaseMessage

import config


def get_llm(temperature: float = 0.0):
    """Return a ChatOpenAI client. Needs OPENAI_API_KEY in the environment."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.OPENAI_MODEL, temperature=temperature)


def render_prompt(messages: list[BaseMessage]) -> str:
    """Flatten a message list into readable text for the prompt trace."""
    return "\n\n".join(f"[{m.type.upper()}]\n{m.content}" for m in messages)


# ---------------------------------------------------------------- mock

_POSITIVE = ("thank", "thanks", "great", "appreciate", "excellent", "helpful", "love", "awesome", "resolved quickly")
_NEGATIVE = ("not ", "n't", "still", "never", "worst", "terrible", "unacceptable", "failed",
             "problem", "issue", "disappointed", "charged twice", "delay", "frustrat")
_QUERY = ("status", "ticket", "check", "update on", "what is", "where is", "?")


class _MockStructured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        text = messages[-1].content
        name = self.schema.__name__
        if name == "Classification":
            return self.schema(**_mock_classify(text))
        if name == "TicketExtraction":
            m = re.search(r"(?<!\d)\d{6}(?!\d)", text.replace(" ", ""))
            return self.schema(ticket_id=m.group(0) if m else None)
        if name == "JudgeScore":
            return self.schema(empathy=4, clarity=4, tone=4, relevance=4, rationale="mock judge")
        raise NotImplementedError(name)


def _mock_classify(text: str) -> dict:
    t = text.lower()
    has_ticket_no = re.search(r"(?<!\d)\d{6}(?!\d)", t) is not None
    if has_ticket_no or (any(k in t for k in _QUERY) and not any(k in t for k in _NEGATIVE)):
        return {"label": "query", "confidence": 0.8, "reasoning": "mock: query keywords"}
    complaint_markers = ("but ", "still", "n't", "not ", "never")
    if any(k in t for k in _POSITIVE) and not any(k in t for k in complaint_markers):
        return {"label": "positive_feedback", "confidence": 0.8, "reasoning": "mock: thanks without complaint"}
    if any(k in t for k in _NEGATIVE):
        return {"label": "negative_feedback", "confidence": 0.8, "reasoning": "mock: negative keywords"}
    if any(k in t for k in _POSITIVE):
        return {"label": "positive_feedback", "confidence": 0.8, "reasoning": "mock: positive keywords"}
    return {"label": "query", "confidence": 0.4, "reasoning": "mock: default"}


class MockLLM:
    """Deterministic stand-in for ChatOpenAI. Not a classifier to evaluate."""

    def with_structured_output(self, schema):
        return _MockStructured(schema)

    def invoke(self, messages):
        system = messages[0].content
        if "POSITIVE_REPLY" in system:
            name = re.search(r"Customer name: (.+)", messages[-1].content).group(1).strip()
            return AIMessage(
                content=f"Thank you for your kind words, {name}! We're delighted to assist you. "
                        "It's great to hear everything is sorted."
            )
        if "STATUS_FOLLOWUP" in system:
            return AIMessage(content="Thanks for your patience while our team looks after this for you.")
        if "EMPATHY_LINE" in system:
            return AIMessage(content="We're truly sorry for the trouble this has caused you.")
        return AIMessage(content="OK")
