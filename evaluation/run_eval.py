"""Run the evaluation set through the multi-agent system and report metrics.

Usage (from the project root):
  python -m evaluation.run_eval                    # real OpenAI, with LLM judge
  python -m evaluation.run_eval --no-judge         # skip the judge (cheaper, faster)
  python -m evaluation.run_eval --mock             # offline pipeline check (mock LLM)
  python -m evaluation.run_eval --ids P17,N13,Q13  # run selected cases only
  python -m evaluation.run_eval --fail-under 0.9   # exit 1 if routing success < 90%
  python -m evaluation.run_eval --category hard    # only one category (standard, edge, hard)
  python -m evaluation.run_eval --compare evaluation/results/baseline_gpt-4o-mini.json
                                                   # print before/after deltas on the shared cases

Each run uses a fresh, seeded temporary database, so it never touches
data/support.db and results are repeatable. Results are written to
evaluation/results/ as eval_<timestamp>.json, eval_<timestamp>.csv and latest.json.
"""
import argparse
import csv
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import config
from db.seed import seed
from evaluation.checks import run_checks
from evaluation.judge import JUDGE_DIMENSIONS, judge_response
from evaluation.metrics import (accuracy, confusion_matrix, macro_f1, per_class_metrics,
                                percentile, rate)
from graph import ROUTES, SupportAgent

EVAL_DIR = Path(__file__).resolve().parent
CASES_PATH = EVAL_DIR / "test_cases.json"
RESULTS_DIR = EVAL_DIR / "results"
LABELS = list(ROUTES.keys())
HANDLERS = set(ROUTES.values())


def load_cases(path: Path = CASES_PATH, ids: Optional[list[str]] = None,
               categories: Optional[list[str]] = None) -> list[dict]:
    cases = json.loads(Path(path).read_text())["cases"]
    if ids:
        wanted = set(ids)
        cases = [c for c in cases if c["id"] in wanted]
    if categories:
        cats = set(categories)
        cases = [c for c in cases if c.get("category", "standard") in cats]
    return cases


def _actual_route(agent_path: list[str]) -> Optional[str]:
    return next((step for step in agent_path if step in HANDLERS), None)


def evaluate_case(case: dict, agent: SupportAgent, judge_llm, db_path: str) -> dict:
    t0 = time.perf_counter()
    result = agent.run(case["message"], case.get("customer_name"))
    latency = round((time.perf_counter() - t0) * 1000, 1)

    expected_route = ROUTES[case["expected_label"]]
    actual_route = _actual_route(result.get("agent_path", []))
    checks = run_checks(case, result, db_path)

    judge = None
    if judge_llm is not None and result.get("response"):
        try:
            judge = judge_response(case["message"], result.get("classification"),
                                   result["response"], judge_llm)
        except Exception as e:  # a judge failure shouldn't fail the case
            judge = {"error": str(e)}

    agent_status = {t["agent"]: t["status"] for t in result.get("trace", []) if "agent" in t}

    return {
        "id": case["id"],
        "category": case.get("category", "standard"),
        "message": case["message"],
        "customer_name": case.get("customer_name"),
        "expected_label": case["expected_label"],
        "predicted_label": result.get("classification"),
        "confidence": result.get("confidence"),
        "label_correct": result.get("classification") == case["expected_label"],
        "expected_route": expected_route,
        "actual_route": actual_route,
        "routed_ok": actual_route == expected_route and not result.get("error"),
        "error": result.get("error"),
        "response": result.get("response"),
        "ticket_id": result.get("ticket_id"),
        "db_action": result.get("db_action"),
        "checks": checks,
        "checks_passed": all(c["passed"] for c in checks),
        "judge": judge,
        "agent_status": agent_status,
        "latency_ms": latency,
        "notes": case.get("notes", ""),
    }


def summarize(rows: list[dict]) -> dict:
    y_true = [r["expected_label"] for r in rows]
    y_pred = [r["predicted_label"] for r in rows]
    per_class = per_class_metrics(y_true, y_pred, LABELS)

    by_category = {}
    for cat in sorted({r["category"] for r in rows}):
        subset = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "cases": len(subset),
            "accuracy": accuracy([r["expected_label"] for r in subset], [r["predicted_label"] for r in subset]),
            "routing_success_rate": rate([r["routed_ok"] for r in subset]),
        }

    check_names = sorted({c["name"] for r in rows for c in r["checks"]})
    check_rates = {}
    for name in check_names:
        flags = [c["passed"] for r in rows for c in r["checks"] if c["name"] == name]
        check_rates[name] = {"pass_rate": rate(flags), "runs": len(flags)}

    agent_rates = {}
    for agent in sorted({a for r in rows for a in r["agent_status"]}):
        statuses = [r["agent_status"][agent] for r in rows if agent in r["agent_status"]]
        agent_rates[agent] = {"success_rate": rate([s == "success" for s in statuses]), "runs": len(statuses)}

    judged = [r for r in rows if r["judge"] and "error" not in r["judge"]]
    judge_summary = None
    if judged:
        judge_summary = {"cases_judged": len(judged), "overall": {}, "by_label": {}}
        for dim in JUDGE_DIMENSIONS + ("average",):
            judge_summary["overall"][dim] = round(sum(r["judge"][dim] for r in judged) / len(judged), 2)
        for label in LABELS:
            subset = [r for r in judged if r["expected_label"] == label]
            if subset:
                judge_summary["by_label"][label] = {
                    dim: round(sum(r["judge"][dim] for r in subset) / len(subset), 2)
                    for dim in JUDGE_DIMENSIONS + ("average",)
                }

    latencies = [r["latency_ms"] for r in rows]
    return {
        "cases": len(rows),
        "classification": {
            "accuracy": accuracy(y_true, y_pred),
            "macro_f1": macro_f1(per_class),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(y_true, y_pred, LABELS),
        },
        "routing_success_rate": rate([r["routed_ok"] for r in rows]),
        "response_checks": {
            "all_checks_pass_rate": rate([r["checks_passed"] for r in rows]),
            "by_check": check_rates,
        },
        "agent_success_rates": agent_rates,
        "by_category": by_category,
        "judge": judge_summary,
        "latency_ms": {"p50": percentile(latencies, 50), "p95": percentile(latencies, 95)},
        "misclassified": [r["id"] for r in rows if not r["label_correct"]],
        "failed_checks": [r["id"] for r in rows if not r["checks_passed"]],
    }


def run_evaluation(cases: list[dict], use_mock: bool = False, use_judge: bool = True,
                   progress: Optional[Callable[[int, int, dict], None]] = None) -> dict:
    """Run all cases against a fresh seeded temp DB and return the full report."""
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "eval.db")
        seed(db_path, reset=True)
        agent = SupportAgent(use_mock=use_mock, db_path=db_path)

        judge_llm = None
        if use_judge:
            if use_mock:
                from agents.llm import MockLLM
                judge_llm = MockLLM()
            else:
                from agents.llm import get_llm
                judge_llm = get_llm(0.0)

        rows = []
        for i, case in enumerate(cases, 1):
            row = evaluate_case(case, agent, judge_llm, db_path)
            rows.append(row)
            if progress:
                progress(i, len(cases), row)

    return {
        "run": {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": "mock" if use_mock else config.OPENAI_MODEL,
            "judge": ("mock" if use_mock else config.OPENAI_MODEL) if use_judge else None,
            "cases_file": str(CASES_PATH.relative_to(EVAL_DIR.parent)),
        },
        "summary": summarize(rows),
        "cases": rows,
    }


def save_report(report: dict, out_dir: Path = RESULTS_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"eval_{stamp}.json"
    csv_path = out_dir / f"eval_{stamp}.csv"

    text = json.dumps(report, indent=2, default=str)
    json_path.write_text(text)
    (out_dir / "latest.json").write_text(text)

    fields = ["id", "category", "expected_label", "predicted_label", "confidence", "label_correct",
              "routed_ok", "checks_passed", "failed_checks", "judge_avg", "latency_ms",
              "ticket_id", "message", "response", "error"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in report["cases"]:
            w.writerow({
                **{k: r.get(k) for k in fields},
                "failed_checks": ";".join(c["name"] for c in r["checks"] if not c["passed"]),
                "judge_avg": (r["judge"] or {}).get("average"),
            })
    return {"json": str(json_path), "csv": str(csv_path)}


def print_summary(report: dict) -> None:
    s = report["summary"]
    c = s["classification"]
    print("\n" + "=" * 64)
    print(f"Model: {report['run']['model']}   Judge: {report['run']['judge']}   Cases: {s['cases']}")
    print("=" * 64)
    print(f"Classification accuracy : {c['accuracy']:.1%}   (macro F1 {c['macro_f1']:.3f})")
    print(f"Routing success rate    : {s['routing_success_rate']:.1%}")
    print(f"All checks passed       : {s['response_checks']['all_checks_pass_rate']:.1%}")
    print(f"Latency p50 / p95       : {s['latency_ms']['p50']} ms / {s['latency_ms']['p95']} ms")

    print("\nPer class            precision  recall    f1   support")
    for label, m in c["per_class"].items():
        print(f"  {label:<18} {m['precision']:>9.3f} {m['recall']:>7.3f} {m['f1']:>6.3f} {m['support']:>8}")

    print("\nConfusion matrix (rows = expected, cols = predicted)")
    cols = list(next(iter(c["confusion_matrix"].values())).keys())
    short = {"positive_feedback": "positive", "negative_feedback": "negative", "query": "query", "error": "error"}
    print("  " + " " * 18 + "".join(f"{short.get(col, col):>10}" for col in cols))
    for label, row in c["confusion_matrix"].items():
        print(f"  {label:<18}" + "".join(f"{row[col]:>10}" for col in cols))

    print("\nBy category")
    for cat, m in s["by_category"].items():
        print(f"  {cat:<10} accuracy {m['accuracy']:.1%}   routing {m['routing_success_rate']:.1%}   ({m['cases']} cases)")

    print("\nAgent success rates")
    for agent, m in s["agent_success_rates"].items():
        print(f"  {agent:<28} {m['success_rate']:.1%}  ({m['runs']} runs)")

    if s["judge"]:
        o = s["judge"]["overall"]
        print("\nLLM judge (1-5)  " + "  ".join(f"{d} {o[d]}" for d in JUDGE_DIMENSIONS) + f"  | avg {o['average']}")
        for label, m in s["judge"]["by_label"].items():
            print(f"  {label:<18} avg {m['average']}  (empathy {m['empathy']}, clarity {m['clarity']})")

    if s["misclassified"]:
        print(f"\nMisclassified: {', '.join(s['misclassified'])}")
    if s["failed_checks"]:
        print(f"Failed checks: {', '.join(s['failed_checks'])}")
    print()


def _headline(summary: dict) -> dict:
    """Flatten the metrics worth comparing between runs."""
    out = {
        "classification accuracy": summary["classification"]["accuracy"],
        "routing success rate": summary["routing_success_rate"],
        "all checks passed": summary["response_checks"]["all_checks_pass_rate"],
    }
    judge = summary.get("judge")
    if judge:
        for dim, v in judge["overall"].items():
            out[f"judge {dim}"] = v
        for label, dims in judge["by_label"].items():
            out[f"judge empathy ({label})"] = dims["empathy"]
            out[f"judge average ({label})"] = dims["average"]
    return out


def compare_reports(current: dict, baseline: dict) -> list[dict]:
    """Compare on the cases both runs share, so new cases don't skew the deltas."""
    shared = {r["id"] for r in baseline["cases"]}
    current_rows = [r for r in current["cases"] if r["id"] in shared]
    base_rows = [r for r in baseline["cases"] if r["id"] in {r["id"] for r in current_rows}]
    if not current_rows:
        return []
    now, before = _headline(summarize(current_rows)), _headline(summarize(base_rows))
    return [
        {"metric": k, "baseline": before.get(k), "current": now[k],
         "delta": round(now[k] - before[k], 4) if before.get(k) is not None else None,
         "shared_cases": len(current_rows)}
        for k in now
    ]


def print_comparison(rows: list[dict], baseline_path: str) -> None:
    if not rows:
        print("No cases in common with the baseline; nothing to compare.")
        return
    print(f"Comparison with {baseline_path} on {rows[0]['shared_cases']} shared cases")
    print(f"  {'metric':<38}{'baseline':>10}{'current':>10}{'delta':>10}")
    for r in rows:
        b = "-" if r["baseline"] is None else f"{r['baseline']:.3g}" if r["baseline"] > 1 else f"{r['baseline']:.1%}"
        c = f"{r['current']:.3g}" if r["current"] > 1 else f"{r['current']:.1%}"
        if r["delta"] is None:
            d = "-"
        elif r["current"] > 1 or (r["baseline"] or 0) > 1:
            d = f"{r['delta']:+.2f}"
        else:
            d = f"{r['delta']:+.1%}"
        print(f"  {r['metric']:<38}{b:>10}{c:>10}{d:>10}")
    print()


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate the banking support multi-agent system")
    p.add_argument("--mock", action="store_true", help="use the keyword MockLLM (offline)")
    p.add_argument("--no-judge", action="store_true", help="skip LLM-as-judge scoring")
    p.add_argument("--ids", help="comma-separated case ids to run, e.g. P17,N13")
    p.add_argument("--category", help="comma-separated categories to run: standard, edge, hard")
    p.add_argument("--compare", help="path to an earlier report JSON to compare against")
    p.add_argument("--limit", type=int, help="run only the first N cases")
    p.add_argument("--fail-under", type=float, help="exit 1 if routing success rate is below this (0-1)")
    p.add_argument("--no-save", action="store_true", help="don't write result files")
    args = p.parse_args(argv)

    cases = load_cases(ids=args.ids.split(",") if args.ids else None,
                       categories=args.category.split(",") if args.category else None)
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("No cases selected.")
        return 1

    def progress(i, n, row):
        mark = "PASS" if row["routed_ok"] and row["checks_passed"] else "FAIL"
        print(f"[{i:>3}/{n}] {mark}  {row['id']:<4} expected={row['expected_label']:<18} "
              f"got={str(row['predicted_label']):<18} {row['message'][:45]}")

    report = run_evaluation(cases, use_mock=args.mock, use_judge=not args.no_judge, progress=progress)
    print_summary(report)
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text())
        report["comparison"] = {"baseline": args.compare, "rows": compare_reports(report, baseline)}
        print_comparison(report["comparison"]["rows"], args.compare)

    if not args.no_save:
        paths = save_report(report)
        print(f"Saved: {paths['json']}\n       {paths['csv']}")

    if args.fail_under is not None and report["summary"]["routing_success_rate"] < args.fail_under:
        print(f"Routing success rate below {args.fail_under:.0%}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
