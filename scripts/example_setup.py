"""
One-command setup for the Code Best Practices evaluation project.

This script:
  1. Uploads the dataset (example_dataset.json) to your LangSmith workspace.
  2. Uploads the code evaluator (evaluator.py) to your LangSmith workspace.

Prerequisites:
  - LANGSMITH_API_KEY environment variable must be set.
  - Dependencies installed via uv (uv sync).

Usage:
    source .venv/bin/activate
    python setup.py
"""

import sys

from upload_dataset import main as upload_dataset
from upload_evaluator import main as upload_evaluator


def main():
    print("=" * 60)
    print("Code Best Practices Eval — LangSmith Setup")
    print("=" * 60)

    print("\n[1/2] Uploading dataset...")
    print("-" * 40)
    dataset_id = upload_dataset()

    print(f"\n[2/2] Uploading evaluator...")
    print("-" * 40)
    upload_evaluator()

    print("\n" + "=" * 60)
    print("Setup complete!")
    print("=" * 60)
    print(f"\n  Dataset ID: {dataset_id}")
    print(f"  Dashboard:  https://smith.langchain.com/evaluators")
    print(f"\nTo run the evaluation:")
    print(f"  uv run python scripts/run_eval.py --dataset-name dcode-dataset")


if __name__ == "__main__":
    main()
dcode-dataset")


if __name__ == "__main__":
    main()
_":
    main()
