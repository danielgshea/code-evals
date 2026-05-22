"""
Upload the code best-practices evaluator to LangSmith.

Uses the LangSmith REST API to create or update a custom code evaluator
in the workspace associated with the current LANGSMITH_API_KEY.

Usage:
    source .venv/bin/activate
    python upload_evaluator.py
"""

import os
import sys
import requests


LANGSMITH_API_URL = os.environ.get(
    "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
)
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY")

EVALUATOR_NAME = "Code Best Practices"
EVALUATOR_SOURCE = os.path.join(os.path.dirname(__file__), "..", "evals", "evaluator.py")


def _headers():
    return {
        "X-Api-Key": LANGSMITH_API_KEY,
        "Content-Type": "application/json",
    }


def read_evaluator_code() -> str:
    with open(EVALUATOR_SOURCE) as f:
        return f.read()


def find_existing_evaluator() -> str | None:
    url = f"{LANGSMITH_API_URL}/v1/platform/evaluators"
    params = {"type": "code", "limit": 100}
    resp = requests.get(url, headers=_headers(), params=params)
    resp.raise_for_status()
    data = resp.json()
    for ev in data.get("evaluators", []):
        if ev.get("name") == EVALUATOR_NAME:
            return ev["id"]
    return None


def create_evaluator(code: str) -> dict:
    url = f"{LANGSMITH_API_URL}/v1/platform/evaluators"
    payload = {
        "name": EVALUATOR_NAME,
        "type": "code",
        "code_evaluator": {
            "code": code,
            "language": "python",
        },
    }
    resp = requests.post(url, json=payload, headers=_headers())
    resp.raise_for_status()
    return resp.json()


def update_evaluator(evaluator_id: str, code: str) -> dict:
    url = f"{LANGSMITH_API_URL}/v1/platform/evaluators/{evaluator_id}"
    payload = {
        "name": EVALUATOR_NAME,
        "code_evaluator": {
            "code": code,
            "language": "python",
        },
    }
    resp = requests.patch(url, json=payload, headers=_headers())
    resp.raise_for_status()
    return resp.json()


def main():
    if not LANGSMITH_API_KEY:
        print("Error: LANGSMITH_API_KEY environment variable is not set.")
        sys.exit(1)

    code = read_evaluator_code()
    print(f"Read evaluator code from {EVALUATOR_SOURCE} ({len(code)} chars)")

    existing_id = find_existing_evaluator()
    if existing_id:
        print(f"Found existing evaluator {existing_id}, updating...")
        result = update_evaluator(existing_id, code)
        action = "updated"
    else:
        print("Creating new evaluator...")
        result = create_evaluator(code)
        action = "created"

    evaluator = result.get("evaluator", result)
    evaluator_id = evaluator.get("id", "unknown")
    name = evaluator.get("name", EVALUATOR_NAME)
    feedback_keys = evaluator.get("feedback_keys", [])

    print(f"\nEvaluator {action} successfully!")
    print(f"  Name:          {name}")
    print(f"  ID:            {evaluator_id}")
    print(f"  Feedback keys: {feedback_keys}")
    print(f"\nYou can view it at: https://smith.langchain.com/evaluators")


if __name__ == "__main__":
    main()
