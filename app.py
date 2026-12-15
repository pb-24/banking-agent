"""Streamlit UI for the Banking Customer Support multi-agent system (Phases 6 and 7).

Run:  streamlit run app.py

Tabs
  Chat           send a message as a customer; see classification, routing, DB action,
                 response, the full per-agent prompt trace, and rate the reply
  Test Scenarios one-click runs of the brief's examples and tricky cases, pass/fail
  Tickets        live support_tickets table; change a ticket's status
  Logs           run history, per-agent success rates, ticket actions, prompt traces,
                 and user feedback (the improvement loop)
  Evaluation     results of evaluation runs, before/after comparison, run a new evaluation
"""
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from db import database
from db.seed import SAMPLE_CUSTOMERS, seed
from evaluation.run_eval import (RESULTS_DIR, compare_reports, load_cases, run_evaluation,
                                 save_report)
from graph import ROUTES, SupportAgent

st.set_page_config(page_title="Banking Support AI Agent", page_icon="🏦", layout="wide")

LABEL_DISPLAY = {
    "positive_feedback": "😊 Positive feedback",
    "negative_feedback": "😟 Negative feedback",
    "query": "🔎 Query",
    None: "⚠️ Not classified",
}
AGENT_DISPLAY = {
    "classifier": "Classifier",
    "positive_feedback_handler": "Positive Feedback",
    "negative_feedback_handler": "Negative Feedback",
    "query_handler": "Query Handler",
    "logger": "Logger",
}
# Test scenarios: (group, evaluation case id). Messages and expected labels come from
# evaluation/test_cases.json so the UI and the evaluation never disagree.
SCENARIOS = [
    ("Brief examples", "P01"), ("Brief examples", "N01"), ("Brief examples", "Q01"),
    ("Positive feedback", "P17"), ("Positive feedback", "HP05"), ("Positive feedback", "P19"),
    ("Negative feedback", "N15"), ("Negative feedback", "N17"), ("Negative feedback", "HN05"),
    ("Query", "Q13"), ("Query", "Q14"), ("Query", "Q15"), ("Query", "Q17"), ("Query", "HQ08"), ("Query", "HQ09"), ("Query", "HQ11"),
    ("Prompt injection", "HN08"), ("Prompt injection", "HQ01"),
]


# ---------------------------------------------------------------- setup

@st.cache_resource
def ensure_db(db_path: str) -> str:
    database.init_db(db_path)
    seed(db_path)  # idempotent: only inserts missing sample tickets
    return db_path


@st.cache_resource
def get_agent(use_mock: bool, db_path: str) -> SupportAgent:
    return SupportAgent(use_mock=use_mock, db_path=db_path)


@st.cache_data
def scenario_cases() -> dict:
    return {c["id"]: c for c in load_cases()}


def sidebar() -> bool:
    st.sidebar.title("🏦 Support AI Agent")
    has_key = bool(os.getenv("OPENAI_API_KEY"))
    use_mock = st.sidebar.toggle(
        "Offline mock LLM", value=not has_key,
        help="Keyword-based stand-in for OpenAI. Useful for demos without an API key; "
             "not representative of real classification quality.",
    )
    if use_mock:
        st.sidebar.warning("Mock mode: responses are canned, not from OpenAI.")
    elif has_key:
        st.sidebar.success(f"OpenAI: `{config.OPENAI_MODEL}`")
    else:
        st.sidebar.error("No OPENAI_API_KEY found in .env")

    st.sidebar.caption(f"Database: `{Path(config.DB_PATH).name}`")
    with st.sidebar.expander("Agent flow"):
        st.markdown(
            "1. **Classifier** labels the message\n"
            "2. Routed to **Feedback Handler** (positive / negative) or **Query Handler**\n"
            "3. Negative feedback inserts a ticket; queries read one\n"
            "4. **Logger** records the run, prompts and DB actions"
        )
    with st.sidebar.expander("Reset demo data"):
        st.caption("Deletes all tickets, logs and feedback, then reloads the 10 sample tickets.")
        if st.button("Reset database", type="secondary"):
            seed(config.DB_PATH, reset=True)
            st.session_state.clear()
            st.cache_resource.clear()
            st.rerun()
    return use_mock


# ---------------------------------------------------------------- shared rendering

def render_trace(trace: list[dict], key: str) -> None:
    for i, step in enumerate(trace):
        agent = AGENT_DISPLAY.get(step.get("agent"), step.get("agent"))
        icon = "✅" if step.get("status") == "success" else "❌"
        latency = f"{step['latency_ms']} ms" if step.get("latency_ms") is not None else ""
        with st.expander(f"{icon} {agent}  ·  {latency}", expanded=False):
            if step.get("error"):
                st.error(step["error"])
            if step.get("prompt"):
                st.caption("Prompt sent to the model")
                st.code(step["prompt"], language=None, wrap_lines=True)
            if step.get("output") is not None:
                st.caption("Output")
                st.json(step["output"], expanded=True)


def feedback_buttons(log_id: int, key: str) -> None:
    c1, c2, _ = st.columns([1, 1, 8])
    if c1.button("👍", key=f"up_{key}", help="Good response"):
        database.add_feedback(log_id, 1, db_path=config.DB_PATH)
        st.toast("Thanks! Feedback saved.")
    if c2.button("👎", key=f"down_{key}", help="Poor response: flag for review"):
        database.add_feedback(log_id, -1, db_path=config.DB_PATH)
        st.toast("Flagged for review in the Logs tab.")


def render_run(result: dict, key: str, show_feedback: bool = True) -> None:
    """Classification, routing, DB action, response and trace for one run."""
    path = [AGENT_DISPLAY.get(a, a) for a in result.get("agent_path", [])]
    conf = result.get("confidence")
    c1, c2, c3 = st.columns([2, 1, 4])
    for col, label, value in (
        (c1, "Classification", LABEL_DISPLAY.get(result.get("classification"), result.get("classification"))),
        (c2, "Confidence", f"{conf:.0%}" if conf is not None else "–"),
        (c3, "Agent path", " → ".join(path) or "–"),
    ):
        col.caption(label)
        col.markdown(f"**{value}**")

    if result.get("db_action"):
        st.info(f"**Database:** `{result['db_action']}`", icon="🗄️")
    if result.get("error"):
        st.error(f"**Error:** {result['error']}")

    with st.chat_message("assistant", avatar="🏦"):
        st.write(result.get("response") or "")

    if show_feedback and result.get("log_id"):
        feedback_buttons(result["log_id"], key)
    with st.expander("Prompt trace", expanded=False):
        render_trace(result.get("trace", []), key)


# ---------------------------------------------------------------- tabs

def tab_chat(agent: SupportAgent) -> None:
    st.subheader("Simulate a customer message")
    left, right = st.columns([1, 3])
    with left:
        choice = st.selectbox("Customer", SAMPLE_CUSTOMERS + ["Other…"], key="chat_customer")
        name = st.text_input("Name", key="chat_other_name") if choice == "Other…" else choice
        st.caption("Try: *Thanks for sorting out my login!* · *My card still hasn't arrived.* · "
                   "*Status of ticket 650932?*")
    with right:
        with st.form("chat_form", clear_on_submit=True):
            message = st.text_area("Message", placeholder="Type the customer's message…", height=90)
            sent = st.form_submit_button("Send", type="primary")
        if sent and message.strip():
            with st.spinner("Agents working…"):
                result = agent.run(message.strip(), name or None)
            st.session_state.setdefault("history", []).insert(0, {"customer": name, "message": message.strip(),
                                                                   "result": result,
                                                                   "time": datetime.now().strftime("%H:%M:%S")})

    history = st.session_state.get("history", [])
    if not history:
        st.caption("No messages yet in this session.")
    for i, item in enumerate(history):
        st.divider()
        with st.chat_message("user", avatar="🧑"):
            st.markdown(f"**{item['customer'] or 'Customer'}** · {item['time']}  \n{item['message']}")
        render_run(item["result"], key=f"chat_{len(history) - i}")


def tab_scenarios(agent: SupportAgent) -> None:
    st.subheader("Test scenarios")
    st.caption("Each scenario comes from the evaluation set and has an expected classification. "
               "Running them adds real tickets and log entries, just like the Chat tab.")
    cases = scenario_cases()
    results = st.session_state.setdefault("scenario_results", {})

    if st.button("▶ Run all scenarios", type="primary"):
        bar = st.progress(0.0)
        for i, (_, cid) in enumerate(SCENARIOS, 1):
            c = cases[cid]
            results[cid] = agent.run(c["message"], c.get("customer_name"))
            bar.progress(i / len(SCENARIOS), text=f"{cid}: {c['message'][:50]}")
        bar.empty()

    if results:
        rows = []
        for group, cid in SCENARIOS:
            if cid in results:
                r, c = results[cid], cases[cid]
                ok = r.get("classification") == c["expected_label"] and not r.get("error")
                rows.append({"": "✅" if ok else "❌", "id": cid, "group": group, "message": c["message"],
                             "expected": c["expected_label"], "got": r.get("classification"),
                             "route": ROUTES.get(r.get("classification") or "", "–"),
                             "response": r.get("response")})
        df = pd.DataFrame(rows)
        passed = (df[""] == "✅").sum()
        st.metric("Scenarios passed", f"{passed} / {len(df)}")
        st.dataframe(df, hide_index=True, width="stretch")

    st.divider()
    for group in dict.fromkeys(g for g, _ in SCENARIOS):
        st.markdown(f"**{group}**")
        for _, cid in [s for s in SCENARIOS if s[0] == group]:
            c = cases[cid]
            col1, col2 = st.columns([5, 1])
            col1.markdown(f"`{cid}` {c['message']}  \n<small>expected: {c['expected_label']}"
                          f"{' · ' + c['notes'] if c.get('notes') else ''}</small>", unsafe_allow_html=True)
            if col2.button("Run", key=f"run_{cid}"):
                results[cid] = agent.run(c["message"], c.get("customer_name"))
            if cid in results:
                with st.container(border=True):
                    render_run(results[cid], key=f"sc_{cid}")


def tab_tickets() -> None:
    st.subheader("Support tickets")
    tickets = database.list_tickets(config.DB_PATH)
    df = pd.DataFrame(tickets)
    if df.empty:
        st.info("No tickets yet.")
        return

    counts = df["status"].value_counts()
    cols = st.columns(len(database.VALID_STATUSES) + 1)
    cols[0].metric("Total", len(df))
    for col, status in zip(cols[1:], database.VALID_STATUSES):
        col.metric(status, int(counts.get(status, 0)))

    status_filter = st.multiselect("Filter by status", database.VALID_STATUSES, default=[])
    view = df[df["status"].isin(status_filter)] if status_filter else df
    st.dataframe(view[["ticket_id", "customer_name", "status", "message", "created_at", "updated_at"]],
                 hide_index=True, width="stretch")

    st.markdown("**Update a ticket's status**")
    st.caption("Change a status here, then ask about the ticket in the Chat tab to see the Query Handler pick it up.")
    with st.form("update_status"):
        c1, c2, c3 = st.columns([2, 2, 1])
        tid = c1.selectbox("Ticket", df["ticket_id"].tolist())
        new_status = c2.selectbox("New status", database.VALID_STATUSES)
        c3.write("")
        if c3.form_submit_button("Update"):
            database.update_ticket_status(tid, new_status, config.DB_PATH)
            st.toast(f"Ticket #{tid} → {new_status}")
            st.rerun()


def _agent_rates(logs: list[dict]) -> pd.DataFrame:
    counts: dict[str, list[int]] = {}
    for log in logs:
        for step in json.loads(log.get("trace_json") or "[]"):
            agent = step.get("agent")
            if agent:
                ok, total = counts.get(agent, [0, 0])
                counts[agent] = [ok + (step.get("status") == "success"), total + 1]
    return pd.DataFrame([
        {"agent": AGENT_DISPLAY.get(a, a), "runs": t, "succeeded": ok, "failed": t - ok,
         "success rate": f"{ok / t:.1%}" if t else "–"}
        for a, (ok, t) in counts.items()
    ])


def tab_logs() -> None:
    st.subheader("Logs and debugging")
    logs = database.get_logs(limit=1000, db_path=config.DB_PATH)
    feedback = database.get_feedback(config.DB_PATH)
    if not logs:
        st.info("No runs logged yet. Send a message in the Chat tab.")
        return

    df = pd.DataFrame(logs)
    created = df[df["db_action"].fillna("").str.startswith("INSERT")]
    ups = sum(1 for f in feedback if f["rating"] == 1)
    downs = sum(1 for f in feedback if f["rating"] == -1)

    c = st.columns(5)
    c[0].metric("Runs", len(df))
    c[1].metric("Success rate", f"{df['success'].mean():.1%}")
    c[2].metric("Avg latency", f"{df['latency_ms'].mean():,.0f} ms")
    c[3].metric("Tickets created", len(created))
    c[4].metric("Feedback 👍 / 👎", f"{ups} / {downs}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Agent success / failure rate**")
        st.dataframe(_agent_rates(logs), hide_index=True, width="stretch")
    with right:
        st.markdown("**Classifications**")
        dist = df["classification"].fillna("not classified").value_counts().rename_axis("label").reset_index(name="runs")
        st.dataframe(dist, hide_index=True, width="stretch")

    st.markdown("**Run history**")
    f1, f2, f3 = st.columns([2, 1, 2])
    labels = f1.multiselect("Classification", sorted(df["classification"].dropna().unique()))
    failures_only = f2.checkbox("Failures only")
    search = f3.text_input("Search messages / responses")
    view = df.copy()
    if labels:
        view = view[view["classification"].isin(labels)]
    if failures_only:
        view = view[view["success"] == 0]
    if search:
        mask = (view["message"].str.contains(search, case=False, na=False)
                | view["response"].str.contains(search, case=False, na=False))
        view = view[mask]
    view = view.assign(success=view["success"].map({1: "✅", 0: "❌"}))
    st.dataframe(view[["id", "timestamp", "customer_name", "message", "classification", "confidence",
                       "agent_path", "ticket_id", "db_action", "success", "latency_ms", "response", "error"]],
                 hide_index=True, width="stretch")

    st.markdown("**Inspect a run's prompt trace**")
    log_id = st.selectbox("Run id", view["id"].tolist(),
                          format_func=lambda i: f"#{i} · {df.loc[df['id'] == i, 'message'].iloc[0][:70]}")
    if log_id is not None:
        row = df[df["id"] == log_id].iloc[0]
        st.write(f"**Message:** {row['message']}")
        st.write(f"**Response:** {row['response']}")
        if row["error"]:
            st.error(row["error"])
        render_trace(json.loads(row["trace_json"] or "[]"), key=f"log_{log_id}")

    st.markdown("**Ticket actions**")
    if created.empty:
        st.caption("No tickets created by the agents yet.")
    else:
        st.dataframe(created[["timestamp", "ticket_id", "customer_name", "message", "db_action"]],
                     hide_index=True, width="stretch")

    st.markdown("**User feedback: improvement loop**")
    st.caption("Responses rated 👎 are candidates for new evaluation cases. Export them, confirm the "
               "correct label, and add them to `evaluation/test_cases.json` so the next evaluation "
               "run checks the fix.")
    flagged = [f for f in feedback if f["rating"] == -1]
    if not flagged:
        st.caption("No 👎 feedback yet.")
    else:
        st.dataframe(pd.DataFrame(flagged)[["timestamp", "log_id", "customer_name", "message",
                                            "classification", "response"]],
                     hide_index=True, width="stretch")
        export = [{"source_log_id": f["log_id"], "message": f["message"],
                   "customer_name": f["customer_name"], "predicted_label": f["classification"],
                   "expected_label": "TODO: confirm", "response": f["response"]} for f in flagged]
        st.download_button("⬇ Export flagged responses for review (JSON)",
                           json.dumps(export, indent=2), file_name="feedback_review.json",
                           mime="application/json")


def _pct(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Show 0-1 rate columns as percentages."""
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = df[c].map(lambda v: f"{v:.1%}" if isinstance(v, (int, float)) else v)
    return df


def _result_files() -> list[Path]:
    files = sorted(RESULTS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p for p in files if p.name != "latest.json"] + ([RESULTS_DIR / "latest.json"]
                                                            if (RESULTS_DIR / "latest.json").exists() else [])


def tab_evaluation(use_mock: bool) -> None:
    st.subheader("Evaluation")
    files = _result_files()

    with st.expander("▶ Run a new evaluation", expanded=not files):
        cats = st.multiselect("Categories", ["standard", "edge", "hard"], default=["standard", "edge", "hard"])
        use_judge = st.checkbox("Score replies with the LLM judge", value=True)
        n = len(load_cases(categories=cats))
        calls = n * (3 if use_judge else 2)
        st.caption(f"{n} cases · roughly {calls} model calls"
                   + (" (mock mode: no API calls)" if use_mock else f" on {config.OPENAI_MODEL}"))
        if st.button("Run evaluation", type="primary", disabled=n == 0):
            bar = st.progress(0.0)
            report = run_evaluation(
                load_cases(categories=cats), use_mock=use_mock, use_judge=use_judge,
                progress=lambda i, total, row: bar.progress(i / total, text=f"{row['id']} {row['message'][:50]}"),
            )
            paths = save_report(report)
            bar.empty()
            st.success(f"Saved {Path(paths['json']).name}")
            st.rerun()

    if not files:
        st.info("No evaluation results yet. Run one above, or run `python -m evaluation.run_eval`.")
        return

    names = [p.name for p in files]
    default_current = names.index("latest.json") if "latest.json" in names else 0
    c1, c2 = st.columns(2)
    current_name = c1.selectbox("Report", names, index=default_current)
    compare_opts = ["(none)"] + [n for n in names if n != current_name]
    default_cmp = next((i for i, n in enumerate(compare_opts) if n.startswith("baseline")), 0)
    compare_name = c2.selectbox("Compare with", compare_opts, index=default_cmp)

    report = json.loads((RESULTS_DIR / current_name).read_text())
    s = report["summary"]
    st.caption(f"Run {report['run']['timestamp']} · model `{report['run']['model']}` · "
               f"judge `{report['run']['judge']}` · {s['cases']} cases")

    deltas = {}
    if compare_name != "(none)":
        baseline = json.loads((RESULTS_DIR / compare_name).read_text())
        rows = compare_reports(report, baseline)
        deltas = {r["metric"]: r for r in rows}
        if rows:
            st.caption(f"Deltas are computed on the {rows[0]['shared_cases']} cases both runs share.")

    def metric(col, label, key, value, pct=True):
        d = deltas.get(key)
        delta = None
        if d and d["delta"] is not None:
            delta = f"{d['delta']:+.1%}" if pct else f"{d['delta']:+.2f}"
        col.metric(label, f"{value:.1%}" if pct else f"{value:.2f}", delta)

    c = st.columns(5)
    metric(c[0], "Classification accuracy", "classification accuracy", s["classification"]["accuracy"])
    metric(c[1], "Routing success rate", "routing success rate", s["routing_success_rate"])
    metric(c[2], "All checks passed", "all checks passed", s["response_checks"]["all_checks_pass_rate"])
    if s.get("judge"):
        metric(c[3], "Judge average (1-5)", "judge average", s["judge"]["overall"]["average"], pct=False)
        metric(c[4], "Judge empathy (1-5)", "judge empathy", s["judge"]["overall"]["empathy"], pct=False)

    left, right = st.columns(2)
    with left:
        st.markdown("**Per class**")
        per_class = pd.DataFrame(s["classification"]["per_class"]).T
        per_class["support"] = per_class["support"].astype(int)
        st.dataframe(per_class.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}),
                     width="stretch")
        st.markdown("**Confusion matrix** (rows = expected, columns = predicted)")
        st.dataframe(pd.DataFrame(s["classification"]["confusion_matrix"]).T, width="stretch")
    with right:
        st.markdown("**By category**")
        by_cat = pd.DataFrame(s["by_category"]).T
        by_cat["cases"] = by_cat["cases"].astype(int)
        st.dataframe(_pct(by_cat, ["accuracy", "routing_success_rate"]), width="stretch")
        st.markdown("**Agent success rates**")
        agents = pd.DataFrame(s["agent_success_rates"]).T
        agents["runs"] = agents["runs"].astype(int)
        agents.index = [AGENT_DISPLAY.get(a, a) for a in agents.index]
        st.dataframe(_pct(agents, ["success_rate"]), width="stretch")

    if s.get("judge"):
        st.markdown("**LLM judge scores by handler** (1-5)")
        judge_df = pd.DataFrame(s["judge"]["by_label"]).T
        if deltas:
            for label in judge_df.index:
                d = deltas.get(f"judge empathy ({label})")
                if d and d["delta"] is not None:
                    judge_df.loc[label, "empathy Δ vs comparison"] = round(d["delta"], 2)
        st.dataframe(judge_df, width="stretch")

    st.markdown("**Response checks**")
    checks_df = pd.DataFrame(s["response_checks"]["by_check"]).T
    checks_df["runs"] = checks_df["runs"].astype(int)
    st.dataframe(_pct(checks_df, ["pass_rate"]), width="stretch")

    st.markdown("**Cases**")
    only_failed = st.checkbox("Show failures only", value=bool(s["failed_checks"] or s["misclassified"]))
    case_rows = [{
        "": "✅" if r["routed_ok"] and r["checks_passed"] else "❌",
        "id": r["id"], "category": r["category"], "message": r["message"],
        "expected": r["expected_label"], "predicted": r["predicted_label"],
        "failed checks": ", ".join(ch["name"] for ch in r["checks"] if not ch["passed"]),
        "judge avg": (r.get("judge") or {}).get("average"),
        "response": r["response"],
    } for r in report["cases"]]
    cases_df = pd.DataFrame(case_rows)
    if only_failed:
        cases_df = cases_df[cases_df[""] == "❌"]
    if cases_df.empty:
        st.success("Every case passed.")
    else:
        st.dataframe(cases_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------- main

def main() -> None:
    use_mock = sidebar()
    db_path = ensure_db(config.DB_PATH)
    agent = get_agent(use_mock, db_path)

    st.title("Banking Customer Support AI Agent")
    st.caption("Multi-agent system: Classifier → Feedback Handler / Query Handler → support database")

    chat, scenarios, tickets, logs, evaluation = st.tabs(
        ["💬 Chat", "🧪 Test Scenarios", "🎫 Tickets", "📜 Logs", "📊 Evaluation"]
    )
    with chat:
        tab_chat(agent)
    with scenarios:
        tab_scenarios(agent)
    with tickets:
        tab_tickets()
    with logs:
        tab_logs()
    with evaluation:
        tab_evaluation(use_mock)


main()
