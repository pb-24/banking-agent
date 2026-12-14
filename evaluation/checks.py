"""Deterministic response checks (no LLM involved).

These verify the things that must be exactly right: the required wording,
and that every ticket number and status in a reply matches the database.
Each check returns {"name", "passed", "detail"}.
"""
import re

from agents.feedback import NEGATIVE_TEMPLATE, POSITIVE_PREFIX
from agents.query import (LOOKUP_INTRO, MAX_LISTED, MISSING_TEMPLATE, NO_OPEN_TEMPLATE,
                          NO_TICKETS_TEMPLATE, NOT_FOUND_TEMPLATE, STATUS_TEMPLATE)
from db import database

SIX_DIGITS = re.compile(r"(?<!\d)\d{6}(?!\d)")


def _check(name: str, passed: bool, detail: str = "") -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _positive_checks(case: dict, result: dict) -> list[dict]:
    response = result.get("response") or ""
    name = (case.get("customer_name") or "").strip() or "valued customer"
    prefix = POSITIVE_PREFIX.format(name=name)
    words = len(response.split())
    return [
        _check("positive_prefix", response.startswith(prefix), f"expected to start with: {prefix!r}"),
        _check("positive_length", words <= 60, f"{words} words (max 60)"),
        _check("no_hallucinated_numbers",
               not [n for n in SIX_DIGITS.findall(response) if n not in case["message"]],
               "may echo the customer's own ticket number, but must not invent one"),
    ]


def _negative_checks(case: dict, result: dict, db_path: str) -> list[dict]:
    response = result.get("response") or ""
    tid = result.get("ticket_id") or ""
    ticket = database.get_ticket(tid, db_path) if tid else None
    other_numbers = [n for n in SIX_DIGITS.findall(response) if n != tid]
    return [
        _check("ticket_id_format", bool(re.fullmatch(r"\d{6}", tid)), f"ticket_id={tid!r}"),
        _check("ticket_in_db", ticket is not None, "new ticket row exists"),
        _check("ticket_status_open", bool(ticket) and ticket["status"] == "Open",
               f"status={ticket['status'] if ticket else None}"),
        _check("ticket_stores_message", bool(ticket) and ticket["message"] == case["message"],
               "ticket row stores the customer's message"),
        _check("negative_template", NEGATIVE_TEMPLATE.format(ticket_id=tid) in response,
               "required apology sentence with the real ticket number"),
        _check("no_hallucinated_numbers", not other_numbers, f"unexpected numbers: {other_numbers}"),
    ]


def _customer_lookup_checks(case: dict, result: dict, db_path: str) -> list[dict]:
    """Checked against the DB at check time, so tickets created earlier in the run count too."""
    response = result.get("response") or ""
    tickets = database.get_tickets_by_customer(case.get("customer_name") or "", db_path)
    own_ids = {t["ticket_id"] for t in tickets}
    mentioned = SIX_DIGITS.findall(response)
    checks = [_check("only_customers_own_tickets", all(n in own_ids for n in mentioned),
                     f"mentioned {mentioned}; customer owns {sorted(own_ids)}")]

    open_tickets = [t for t in tickets if t["status"] in database.OPEN_STATUSES][:MAX_LISTED]
    if not tickets:
        checks.append(_check("no_tickets_message", response == NO_TICKETS_TEMPLATE,
                             "customer has no tickets"))
    elif open_tickets:
        missing = [t["ticket_id"] for t in open_tickets
                   if STATUS_TEMPLATE.format(ticket_id=t["ticket_id"], status=t["status"]) not in response]
        checks.append(_check("lists_open_tickets_with_db_status",
                             response.startswith(LOOKUP_INTRO) and not missing,
                             f"open tickets missing or wrong: {missing}"))
    else:
        latest = tickets[0]
        expected = (f"{NO_OPEN_TEMPLATE} Your most recent ticket #{latest['ticket_id']} "
                    f"is currently marked as: {latest['status']}.")
        checks.append(_check("no_open_tickets_message", response == expected, f"expected: {expected!r}"))
    return checks


def _query_checks(case: dict, result: dict, db_path: str) -> list[dict]:
    response = result.get("response") or ""
    outcome = case.get("expected_outcome")
    if outcome == "customer_lookup":
        return _customer_lookup_checks(case, result, db_path)
    expected_tid = case.get("expected_ticket_id")
    checks = [_check("ticket_id_extracted", result.get("ticket_id") == expected_tid,
                     f"expected {expected_tid!r}, got {result.get('ticket_id')!r}")]

    if outcome == "found":
        ticket = database.get_ticket(expected_tid, db_path)
        db_status = ticket["status"] if ticket else None
        expected = STATUS_TEMPLATE.format(ticket_id=expected_tid, status=db_status)
        # The required status sentence must come first, unchanged; an optional
        # empathy follow-up sentence may come after it.
        checks.append(_check("status_matches_db", response.startswith(expected),
                             f"expected to start with: {expected!r}"))
        others = [n for n in SIX_DIGITS.findall(response) if n != expected_tid]
        checks.append(_check("no_hallucinated_numbers", not others, f"unexpected numbers: {others}"))
        checks.append(_check("seed_status_as_labeled", db_status == case.get("expected_status"),
                             f"db={db_status!r}, label={case.get('expected_status')!r}"))
    elif outcome == "not_found":
        expected = NOT_FOUND_TEMPLATE.format(ticket_id=expected_tid)
        checks.append(_check("not_found_message", response == expected, f"expected: {expected!r}"))
    elif outcome == "missing":
        checks.append(_check("asks_for_ticket_number", response == MISSING_TEMPLATE, "expected the missing-number reply"))
    return checks


def run_checks(case: dict, result: dict, db_path: str) -> list[dict]:
    """Run the checks for the case's EXPECTED label.

    If the message was misrouted, these checks fail too, so the pass rate
    measures end-to-end correctness, not just handler correctness.
    """
    checks = [_check("no_error", not result.get("error"), result.get("error") or "")]
    label = case["expected_label"]
    if label == "positive_feedback":
        checks += _positive_checks(case, result)
    elif label == "negative_feedback":
        checks += _negative_checks(case, result, db_path)
    elif label == "query":
        checks += _query_checks(case, result, db_path)
    return checks
