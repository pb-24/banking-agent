import re

import pytest

from db import database


def test_seed_loads_example_ticket(db_path):
    t = database.get_ticket("650932", db_path)
    assert t is not None and t["status"] == "Resolved"


def test_create_ticket_is_six_digits_and_open(db_path):
    tid = database.create_ticket("Test User", "Card not received", db_path)
    assert re.fullmatch(r"\d{6}", tid)
    assert database.get_ticket(tid, db_path)["status"] == "Open"


def test_ticket_ids_are_unique(db_path):
    ids = {database.create_ticket("U", f"msg {i}", db_path) for i in range(200)}
    assert len(ids) == 200


def test_update_status(db_path):
    assert database.update_ticket_status("538210", "Resolved", db_path)
    assert database.get_ticket("538210", db_path)["status"] == "Resolved"


def test_update_status_rejects_invalid(db_path):
    with pytest.raises(ValueError):
        database.update_ticket_status("538210", "Done-ish", db_path)


def test_missing_ticket_returns_none(db_path):
    assert database.get_ticket("000000", db_path) is None
