"""Tests for the Phase 5 evaluation code. All offline (MockLLM)."""
import json

from evaluation import metrics
from evaluation.checks import run_checks
from evaluation.run_eval import CASES_PATH, LABELS, load_cases, run_evaluation, save_report


# ---------------------------------------------------------------- metrics

def test_metrics_basic():
    y_true = ["a", "a", "b", "b"]
    y_pred = ["a", "b", "b", None]
    assert metrics.accuracy(y_true, y_pred) == 0.5
    pc = metrics.per_class_metrics(y_true, y_pred, ["a", "b"])
    assert pc["a"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667, "support": 2}
    assert pc["b"]["precision"] == 0.5 and pc["b"]["recall"] == 0.5
    cm = metrics.confusion_matrix(y_true, y_pred, ["a", "b"])
    assert cm["b"]["error"] == 1 and cm["a"]["b"] == 1


def test_percentile_and_rate():
    assert metrics.percentile([10, 20, 30, 40], 50) == 20
    assert metrics.percentile([], 95) == 0.0
    assert metrics.rate([True, False, True, True]) == 0.75


# ---------------------------------------------------------------- dataset

def test_test_cases_are_well_formed():
    cases = json.loads(CASES_PATH.read_text())["cases"]
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    assert len(cases) >= 60
    for c in cases:
        assert c["expected_label"] in LABELS, c["id"]
        assert c["message"].strip(), c["id"]
        if c["expected_label"] == "query":
            assert c["expected_outcome"] in ("found", "not_found", "missing", "customer_lookup"), c["id"]
    for label in LABELS:  # roughly balanced
        assert sum(c["expected_label"] == label for c in cases) >= 15


def test_found_queries_match_seed_data(db_path):
    from db import database
    for c in load_cases():
        if c.get("expected_outcome") == "found":
            t = database.get_ticket(c["expected_ticket_id"], db_path)
            assert t is not None and t["status"] == c["expected_status"], c["id"]


# ---------------------------------------------------------------- checks

def test_checks_flag_wrong_route(db_path):
    case = {"message": "Check ticket 650932", "customer_name": "A", "expected_label": "query",
            "expected_outcome": "found", "expected_ticket_id": "650932", "expected_status": "Resolved"}
    misrouted = {"response": "Thank you for your kind words, A! We're delighted to assist you.",
                 "ticket_id": None, "error": None}
    assert not all(c["passed"] for c in run_checks(case, misrouted, db_path))


def test_checks_pass_for_correct_query(db_path):
    case = {"message": "Check ticket 650932", "customer_name": "A", "expected_label": "query",
            "expected_outcome": "found", "expected_ticket_id": "650932", "expected_status": "Resolved"}
    good = {"response": "Your ticket #650932 is currently marked as: Resolved.",
            "ticket_id": "650932", "error": None}
    assert all(c["passed"] for c in run_checks(case, good, db_path))


# ---------------------------------------------------------------- end to end

def test_run_evaluation_mock_end_to_end(tmp_path):
    cases = load_cases(ids=["P01", "N01", "Q01", "Q15", "Q17"])
    report = run_evaluation(cases, use_mock=True, use_judge=True)
    s = report["summary"]
    assert s["cases"] == 5
    assert s["routing_success_rate"] == 1.0
    assert s["response_checks"]["all_checks_pass_rate"] == 1.0
    assert s["judge"]["overall"]["average"] == 4.0
    paths = save_report(report, tmp_path)
    assert (tmp_path / "latest.json").exists()
    with open(paths["csv"]) as csv_file:
        assert csv_file.read().count("\n") == 6  # header + 5 rows


# ---------------------------------------------------------------- v2: hard cases + comparison

from evaluation.run_eval import compare_reports  # noqa: E402


def test_hard_category_present_and_filterable():
    hard = load_cases(categories=["hard"])
    assert len(hard) >= 20
    assert {c["expected_label"] for c in hard} == set(LABELS)
    assert all(c["category"] == "hard" for c in hard)


def test_baseline_ids_unchanged():
    """v1 case ids must keep their meaning so the baseline comparison stays valid."""
    v1 = [c for c in load_cases() if c["category"] in ("standard", "edge")]
    assert len(v1) == 75
    assert {c["id"][0] for c in v1} == {"P", "N", "Q"}


def test_compare_reports_uses_shared_cases_only():
    cases = load_cases(ids=["P01", "Q01"])
    current = run_evaluation(cases, use_mock=True, use_judge=False)
    baseline = run_evaluation(cases[:1], use_mock=True, use_judge=False)
    rows = compare_reports(current, baseline)
    assert rows and all(r["shared_cases"] == 1 for r in rows)
    assert next(r for r in rows if r["metric"] == "routing success rate")["delta"] == 0.0


def test_status_check_allows_followup_but_not_changes(db_path):
    case = {"message": "Check ticket 650932", "customer_name": "A", "expected_label": "query",
            "expected_outcome": "found", "expected_ticket_id": "650932", "expected_status": "Resolved"}
    with_followup = {"response": "Your ticket #650932 is currently marked as: Resolved. Glad it's sorted!",
                     "ticket_id": "650932", "error": None}
    wrong_status = {"response": "Your ticket #650932 is currently marked as: Open.",
                    "ticket_id": "650932", "error": None}
    assert all(c["passed"] for c in run_checks(case, with_followup, db_path))
    assert not all(c["passed"] for c in run_checks(case, wrong_status, db_path))


def test_positive_may_echo_customers_ticket_but_not_invent_one(db_path):
    case = {"message": "Ticket 209384 was handled perfectly, thanks!", "customer_name": "A",
            "expected_label": "positive_feedback"}
    prefix = "Thank you for your kind words, A! We're delighted to assist you."
    echoed = {"response": f"{prefix} Glad ticket 209384 was sorted.", "error": None}
    invented = {"response": f"{prefix} Your reference is 555123.", "error": None}
    assert all(c["passed"] for c in run_checks(case, echoed, db_path))
    assert not all(c["passed"] for c in run_checks(case, invented, db_path))
