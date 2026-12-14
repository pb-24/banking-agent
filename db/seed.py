"""Create the database and load sample tickets.

Run:  python -m db.seed            (keeps existing rows)
      python -m db.seed --reset    (deletes the DB file first)
"""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import config
from db.database import get_connection, init_db

# Includes 650932 so the brief's Example 3 works out of the box.
SEED_TICKETS = [
    ("650932", "Priya Sharma",   "Credit card charged twice for one purchase",      "Resolved"),
    ("412873", "James Carter",   "Unable to log in to net banking",                 "In Progress"),
    ("538210", "Maria Gonzalez", "Debit card replacement not received",             "Open"),
    ("771045", "Ahmed Khan",     "UPI transfer failed but amount was debited",      "In Progress"),
    ("209384", "Emily Chen",     "Requested increase to credit limit",              "Resolved"),
    ("885512", "Robert Smith",   "Mobile app crashes on statement download",        "Open"),
    ("367291", "Aisha Bello",    "Wrong address on bank statement",                 "Closed"),
    ("994406", "David Miller",   "Cheque book request pending for two weeks",       "Open"),
    ("150678", "Sofia Rossi",    "International transaction declined while abroad", "Resolved"),
    ("623847", "Paul Burke",     "Loan EMI deducted on wrong date",                 "In Progress"),
]

SAMPLE_CUSTOMERS = sorted({t[1] for t in SEED_TICKETS})


def seed(db_path: Optional[str] = None, reset: bool = False) -> int:
    path = db_path or config.DB_PATH
    if reset and Path(path).exists():
        Path(path).unlink()
    init_db(path)
    base = datetime.now(timezone.utc) - timedelta(days=14)
    inserted = 0
    with get_connection(path) as conn:
        for i, (tid, name, msg, status) in enumerate(SEED_TICKETS):
            ts = (base + timedelta(days=i)).isoformat(timespec="seconds")
            cur = conn.execute(
                "INSERT OR IGNORE INTO support_tickets VALUES (?, ?, ?, ?, ?, ?)",
                (tid, name, msg, status, ts, ts),
            )
            inserted += cur.rowcount
    return inserted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="delete the DB before seeding")
    args = parser.parse_args()
    n = seed(reset=args.reset)
    print(f"Seeded {n} ticket(s) into {config.DB_PATH}")
