"""LLM-as-judge: scores each reply 1-5 on empathy, clarity, tone and relevance."""
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

JUDGE_DIMENSIONS = ("empathy", "clarity", "tone", "relevance")


class JudgeScore(BaseModel):
    empathy: int = Field(ge=1, le=5, description="Acknowledges the customer's feelings and situation")
    clarity: int = Field(ge=1, le=5, description="Easy to understand; next step or status is unambiguous")
    tone: int = Field(ge=1, le=5, description="Professional, warm, appropriate for a bank")
    relevance: int = Field(ge=1, le=5, description="Addresses what the customer actually said")
    rationale: str = Field(description="One or two sentences explaining the scores")


JUDGE_SYSTEM = """You are a strict quality reviewer for a bank's customer support replies.
Score the support reply on four dimensions, each from 1 (poor) to 5 (excellent).

empathy:
  5 = clearly acknowledges the customer's specific situation or feelings
  3 = generic politeness ("we apologize for the inconvenience") without specifics
  1 = cold, dismissive or ignores the customer's feelings
  For a plain status lookup, a neutral, polite reply can score 3-4.
clarity:
  5 = the customer knows exactly what happened and what happens next (e.g. ticket number, status)
  3 = understandable but vague or missing a next step
  1 = confusing or contradictory
tone:
  5 = professional, warm and appropriate for a bank
  3 = acceptable but stiff, robotic or slightly too casual
  1 = rude, sarcastic or unprofessional
relevance:
  5 = directly addresses what the customer said
  3 = partly addresses it
  1 = unrelated to the customer's message, or treats a complaint as praise (or vice versa)

Be critical; reserve 5 for replies you could not meaningfully improve."""


def build_judge_messages(message: str, label: Optional[str], response: str):
    return [
        SystemMessage(content=JUDGE_SYSTEM),
        HumanMessage(content=(
            f"Customer message: {message}\n"
            f"Classification used by the system: {label}\n"
            f"Support reply: {response}"
        )),
    ]


def judge_response(message: str, label: Optional[str], response: str, llm) -> dict:
    scores: JudgeScore = llm.with_structured_output(JudgeScore).invoke(
        build_judge_messages(message, label, response)
    )
    out = scores.model_dump()
    out["average"] = round(sum(out[d] for d in JUDGE_DIMENSIONS) / len(JUDGE_DIMENSIONS), 2)
    return out
