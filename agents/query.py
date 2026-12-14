"""Query Handler Agent: extract a ticket number, look it up, report its status.

Extraction is regex-first (deterministic, testable) with an LLM fallback for
messages like "ticket six five zero nine three two" or "650 932".
"""
import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agents.llm import render_prompt
from db import database

TICKET_RE = re.compile(r"(?<!\d)\d{6}(?!\d)")

STATUS_TEMPLATE = "Your ticket #{ticket_id} is currently marked as: {status}."
NOT_FOUND_TEMPLATE = (
    "We couldn't find a ticket with the number #{ticket_id}. "
    "Please double-check the number, or describe your issue and we'll open a new ticket."
)
MISSING_TEMPLATE = (
    "We'd be happy to check on that for you. Could you share your 6-digit ticket number? "
    "If you don't have one yet, just describe the issue and we'll open a ticket for you."
)


class TicketExtraction(BaseModel):
    ticket_id: Optional[str] = Field(
        default=None, description="The 6-digit ticket number as digits only, or null if none"
    )


EXTRACT_SYSTEM = """Extract the support ticket number from the customer's message.
A ticket number is exactly 6 digits. It may be written with spaces, dashes or in words
(e.g. "650 932", "650-932", "six five zero nine three two").
Return it as 6 digits only. If there is no ticket number, return null."""


def extract_ticket_id(message: str, llm=None) -> dict:
    """Return {'ticket_id': str|None, 'method': 'regex'|'llm'|'none', 'prompt': str|None}."""
    m = TICKET_RE.search(message)
    if m:
        return {"ticket_id": m.group(0), "method": "regex", "prompt": None}

    if llm is None:
        return {"ticket_id": None, "method": "none", "prompt": None}

    messages = [SystemMessage(content=EXTRACT_SYSTEM), HumanMessage(content=message)]
    result: TicketExtraction = llm.with_structured_output(TicketExtraction).invoke(messages)
    candidate = (result.ticket_id or "").strip()
    # guardrail: only accept a clean 6-digit answer from the LLM
    if TICKET_RE.fullmatch(candidate):
        return {"ticket_id": candidate, "method": "llm", "prompt": render_prompt(messages)}
    return {"ticket_id": None, "method": "none", "prompt": render_prompt(messages)}


def handle_query(message: str, llm, db_path: Optional[str] = None) -> dict:
    extraction = extract_ticket_id(message, llm)
    ticket_id = extraction["ticket_id"]

    if not ticket_id:
        return {
            "response": MISSING_TEMPLATE,
            "prompt": extraction["prompt"],
            "db_action": None,
            "ticket_id": None,
            "extraction_method": extraction["method"],
            "ticket_found": False,
        }

    ticket = database.get_ticket(ticket_id, db_path=db_path)
    if ticket is None:
        return {
            "response": NOT_FOUND_TEMPLATE.format(ticket_id=ticket_id),
            "prompt": extraction["prompt"],
            "db_action": f"SELECT support_tickets ticket_id={ticket_id} -> not found",
            "ticket_id": ticket_id,
            "extraction_method": extraction["method"],
            "ticket_found": False,
        }

    return {
        "response": STATUS_TEMPLATE.format(ticket_id=ticket_id, status=ticket["status"]),
        "prompt": extraction["prompt"],
        "db_action": f"SELECT support_tickets ticket_id={ticket_id} -> {ticket['status']}",
        "ticket_id": ticket_id,
        "extraction_method": extraction["method"],
        "ticket_found": True,
    }
