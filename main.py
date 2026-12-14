"""Command-line demo.

  python main.py --demo                 # run the three examples from the brief
  python main.py                        # interactive chat
  python main.py --mock --demo          # no OpenAI key needed (keyword mock LLM)
  python main.py --show-trace --demo    # also print per-agent prompts and outputs
"""
import argparse
import json

from db.seed import seed
from graph import SupportAgent

DEMO = [
    ("Priya Sharma", "Thanks for sorting out my net banking login issue."),
    ("Maria Gonzalez", "My debit card replacement still hasn't arrived."),
    ("Paul Burke", "Could you check the status of ticket 650932?"),
]


def show(result: dict, show_trace: bool) -> None:
    print(f"  Classification: {result.get('classification')} (confidence {result.get('confidence')})")
    print(f"  Agent path:     {' -> '.join(result.get('agent_path', []))}")
    if result.get("db_action"):
        print(f"  DB action:      {result['db_action']}")
    if result.get("error"):
        print(f"  ERROR:          {result['error']}")
    print(f"  Response:       {result.get('response')}")
    if show_trace:
        print("  Trace:")
        print(json.dumps(result.get("trace", []), indent=2, default=str))
    print()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true", help="use the keyword MockLLM instead of OpenAI")
    p.add_argument("--demo", action="store_true", help="run the three examples from the brief")
    p.add_argument("--show-trace", action="store_true")
    args = p.parse_args()

    seed()  # idempotent; makes sure the DB and sample tickets exist
    agent = SupportAgent(use_mock=args.mock)

    if args.demo:
        for name, msg in DEMO:
            print(f"[{name}] {msg}")
            show(agent.run(msg, name), args.show_trace)
        return

    name = input("Customer name: ").strip() or None
    print("Type a message (blank line to quit).\n")
    while True:
        msg = input("> ").strip()
        if not msg:
            break
        show(agent.run(msg, name), args.show_trace)


if __name__ == "__main__":
    main()
