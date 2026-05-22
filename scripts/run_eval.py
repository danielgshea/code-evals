"""
Run the Code Best Practices evaluator locally against a LangSmith dataset.

The dataset contains coding-agent thread turns where:
  - example.inputs  = the agent input (prompt / graph state)
  - example.outputs = the agent output (messages, files, todos, etc.)

The evaluator extracts Python files from reference_outputs['messages']
(the trace message history) and scores them.

Usage:
    uv run python scripts/run_eval.py
    uv run python scripts/run_eval.py --dataset-name "my-dataset"
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "evals"))

from langsmith import Client
from evaluator import perform_eval as _raw_eval, _extract_files_from_messages

DEFAULT_DATASET_NAME = "dcode-dataset"


def target(inputs: dict) -> dict:
    return inputs


def code_quality_evaluator(
    inputs: dict,
    outputs: dict,
    reference_outputs: dict,
) -> list[dict]:
    messages = None
    if reference_outputs:
        messages = reference_outputs.get("messages")
    if not messages and outputs:
        messages = outputs.get("messages")

    if not messages or not isinstance(messages, list):
        return [
            {"key": "no_code_yet", "score": 1.0},
            {"key": "files_found", "score": 0.0},
        ]

    fake_run = {"outputs": {"messages": messages}}
    result = _raw_eval(fake_run, {})

    if result.get("no_code_yet"):
        return [
            {"key": "no_code_yet", "score": 1.0},
            {"key": "files_found", "score": 0.0},
        ]

    feedback = []
    feedback.append({"key": "no_code_yet", "score": 0.0})
    for metric_name, value in result.items():
        if metric_name == "no_code_yet":
            continue
        if value is None:
            continue
        if isinstance(value, (int, float)):
            feedback.append({"key": metric_name, "score": float(value)})
        elif isinstance(value, bool):
            feedback.append({"key": metric_name, "score": 1.0 if value else 0.0})

    return feedback


def main():
    parser = argparse.ArgumentParser(description="Run code best-practices evaluation")
    parser.add_argument(
        "--dataset-name",
        default=DEFAULT_DATASET_NAME,
        help=f"Name of the LangSmith dataset (default: {DEFAULT_DATASET_NAME})",
    )
    args = parser.parse_args()

    client = Client()

    results = client.evaluate(
        target,
        data=args.dataset_name,
        evaluators=[code_quality_evaluator],
        experiment_prefix="code-best-practices",
        max_concurrency=2,
    )

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    for result in results:
        run = result.get("run")
        example = result.get("example")
        eval_results = result.get("evaluation_results", {})

        example_id = "?"
        if hasattr(example, "id"):
            example_id = str(example.id)[:8]
        elif isinstance(example, dict):
            example_id = str(example.get("id", "?"))[:8]

        ref_outputs = None
        if hasattr(example, "outputs"):
            ref_outputs = example.outputs
        elif isinstance(example, dict):
            ref_outputs = example.get("outputs")

        msgs = ref_outputs.get("messages", []) if ref_outputs else []
        files = _extract_files_from_messages(msgs) if msgs else {}
        file_names = [fp.rsplit("/", 1)[-1] for fp in files]

        print(f"\nExample {example_id}... ({len(msgs)} msgs, files: {file_names})")

        eval_list = eval_results.get("results", [])
        for er in eval_list:
            key = getattr(er, "key", None) or "?"
            score = getattr(er, "score", None)
            comment = getattr(er, "comment", None)
            error = (getattr(er, "extra", None) or {}).get("error", False)
            if error:
                print(f"  ERROR: {comment}")
            elif score is not None:
                print(f"  {key}: {score}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
