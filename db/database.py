"""SQLite data layer: support_tickets + agent_logs.

All ticket numbers and statuses come from here, never from the LLM.
"""
import json
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config

VALID_STATUSES = ("Open", "In Progress", "Resolved", "Closed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id      TEXT PRIMARY KEY,           -- 6-digit string, e.g. '784521'
    customer_name  TEXT NOT NULL,
    message        TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'Open',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_logs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    customer_name   TEXT,
    message         TEXT NOT NULL,
    classification  TEXT,
    confidence      REAL,
    agent_path      TEXT,                       -- e.g. 'classifier -> query_handler'
    ticket_id       TEXT,
    db_action       TEXT,                       -- e.g. 'INSERT', 'SELECT (found)'
    response        TEXT,
    success         INTEGER NOT NULL,           -- 1 / 0
    error           TEXT,
    latency_ms      REAL,
    trace_json      TEXT                        -- full per-agent trace incl. prompts
);

CREATE TABLE IF NOT EXISTS response_feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    log_id      INTEGER NOT NULL REFERENCES agent_logs(id),
    rating      INTEGER NOT NULL,               -- 1 = thumbs up, -1 = thumbs down
    comment     TEXT,
    timestamp   TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: Optional[str] = None):
    path = db_path or config.DB_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------- tickets

def generate_ticket_id(db_path: Optional[str] = None, max_attempts: int = 50) -> str:
    """Return a random 6-digit ticket number not already in the table."""
    with get_connection(db_path) as conn:
        for _ in range(max_attempts):
            candidate = str(100000 + secrets.randbelow(900000))
            exists = conn.execute(
                "SELECT 1 FROM support_tickets WHERE ticket_id = ?", (candidate,)
            ).fetchone()
            if not exists:
                return candidate
    raise RuntimeError("Could not generate a unique ticket id")


def create_ticket(customer_name: str, message: str, db_path: Optional[str] = None) -> str:
    """Insert a new unresolved ticket and return its id."""
    ticket_id = generate_ticket_id(db_path)
    ts = _now()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO support_tickets (ticket_id, customer_name, message, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'Open', ?, ?)",
            (ticket_id, customer_name, message, ts, ts),
        )
    return ticket_id


def get_ticket(ticket_id: str, db_path: Optional[str] = None) -> Optional[dict]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM support_tickets WHERE ticket_id = ?", (ticket_id,)
        ).fetchone()
    return dict(row) if row else None


def get_tickets_by_customer(customer_name: str, db_path: Optional[str] = None) -> list[dict]:
    """All tickets for a customer (case-insensitive name match), newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM support_tickets WHERE lower(trim(customer_name)) = lower(trim(?)) "
            "ORDER BY created_at DESC, rowid DESC",
            (customer_name,),
        ).fetchall()
    return [dict(r) for r in rows]


OPEN_STATUSES = ("Open", "In Progress")


def update_ticket_status(ticket_id: str, status: str, db_path: Optional[str] = None) -> bool:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_STATUSES}")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE support_tickets SET status = ?, updated_at = ? WHERE ticket_id = ?",
            (status, _now(), ticket_id),
        )
    return cur.rowcount == 1


def list_tickets(db_path: Optional[str] = None) -> list[dict]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM support_tickets ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- logs

def log_interaction(entry: dict, db_path: Optional[str] = None) -> int:
    """Insert one run into agent_logs and return its id."""
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO agent_logs (timestamp, customer_name, message, classification, confidence,
                   agent_path, ticket_id, db_action, response, success, error, latency_ms, trace_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                _now(),
                entry.get("customer_name"),
                entry["message"],
                entry.get("classification"),
                entry.get("confidence"),
                entry.get("agent_path"),
                entry.get("ticket_id"),
                entry.get("db_action"),
                entry.get("response"),
                1 if entry.get("success") else 0,
                entry.get("error"),
                entry.get("latency_ms"),
                json.dumps(entry.get("trace", []), default=str),
            ),
        )
        return cur.lastrowid


def get_logs(limit: int = 200, db_path: Optional[str] = None) -> list[dict]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM agent_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------- user feedback (improvement loop)

def add_feedback(log_id: int, rating: int, comment: Optional[str] = None,
                 db_path: Optional[str] = None) -> None:
    """Record a thumbs up (1) or down (-1) for a logged response. Latest rating wins."""
    if rating not in (1, -1):
        raise ValueError("rating must be 1 or -1")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM response_feedback WHERE log_id = ?", (log_id,))
        conn.execute(
            "INSERT INTO response_feedback (log_id, rating, comment, timestamp) VALUES (?, ?, ?, ?)",
            (log_id, rating, comment, _now()),
        )


def get_feedback(db_path: Optional[str] = None) -> list[dict]:
    """Feedback joined with the logged run it rates, newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """SELECT f.id, f.log_id, f.rating, f.comment, f.timestamp,
                      l.message, l.customer_name, l.classification, l.response, l.agent_path
               FROM response_feedback f JOIN agent_logs l ON l.id = f.log_id
               ORDER BY f.id DESC"""
        ).fetchall()
    return [dict(r) for r in rows]
