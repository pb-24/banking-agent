# Banking Customer Support AI Agent (Multi-Agent, LangGraph + OpenAI)

Capstone, Part 1 (Phases 1–4): data layer, Classifier Agent, Feedback Handler, Query Handler, and LangGraph orchestration with per-agent tracing and logging.

## Architecture

```
START -> classify --(positive_feedback)--> positive_feedback_handler --\
                  --(negative_feedback)--> negative_feedback_handler ---> log -> END
                  --(query)------------->  query_handler -------------/
```

| Agent | What it does | LLM? |
|---|---|---|
| Classifier | Structured output (`label`, `confidence`, `reasoning`) with few-shot prompt | Yes (temp 0) |
| Positive feedback | Personalized thank-you; required prefix enforced in code | Yes (temp 0.4) |
| Negative feedback | Creates ticket in SQLite **first**, then adds one LLM empathy line | Yes, for wording only |
| Query | Regex ticket extraction, LLM fallback, DB lookup, status reply | Fallback only |
| Logger | Writes every run (incl. prompt traces) to `agent_logs` | No |

## Design decisions (worth citing in your write-up)
- **The LLM never produces ticket numbers or statuses.** They come from the database, which prevents hallucinated data.
- **Output guardrails.** If the positive reply drifts from the required format, it falls back to the template. Empathy lines that contain digits are dropped.
- **Mixed messages** ("Thanks, but my card still hasn't come") are classified as negative feedback. A complaint about an *existing* ticket number is a query.
- **Graceful failure.** Any node exception returns a safe fallback reply and is logged with `success=0`. That gives you the routing success rate for Part 2.
- **The ticket is created before the LLM call**, so an API failure never loses a complaint.

## Setup
Use Python 3.12 (on macOS: `brew install python@3.12`).
The `.venv312` environment can coexist with an older `.venv` for rollback.
```bash
python3.12 -m venv .venv312
source .venv312/bin/activate   # Windows: .venv312\Scripts\activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env   # add your OPENAI_API_KEY if needed
python -m db.seed           # add sample tickets without deleting existing data
```
For an existing checkout, keep your current `.env` and database. Activate
`.venv312` in each new terminal; the old `.venv` is not modified.
The current LangGraph/LangChain dependencies require a newer Python than 3.9
and avoid the legacy serializer deprecation warning. The Homebrew Python 3.12
interpreter uses OpenSSL rather than the system Python's LibreSSL.

## Run
```bash
python main.py --demo                  # the three examples from the brief (real OpenAI)
python main.py --demo --show-trace     # plus per-agent prompts, outputs and latency
python main.py                         # interactive chat
python main.py --mock --demo           # offline, keyword-based mock LLM (no key needed)
pytest -q                              # 24 tests, all run offline with the mock
python -W error -m pytest -q            # verify no warnings are emitted
```

## Layout
```
config.py            settings from .env
db/database.py       schema, ticket CRUD, unique 6-digit IDs, logging
db/seed.py           sample tickets (includes 650932 = Resolved for Example 3)
agents/llm.py        ChatOpenAI factory + MockLLM
agents/classifier.py Classifier Agent
agents/feedback.py   Positive / Negative Feedback Handler
agents/query.py      Query Handler
graph.py             LangGraph state, nodes, routing, SupportAgent wrapper
main.py              CLI demo
tests/               DB, extraction, routing, guardrail and failure tests
```

## Next (Part 2)
- Phase 5: labeled eval set, classification metrics, routing success rate, LLM-as-judge for empathy and clarity
- Phase 6: Streamlit UI that reads `support_tickets` and `agent_logs`
