"""
Upload the local example_dataset.json to LangSmith.

Creates a new dataset (or skips if one with the same name exists) and
populates it with the examples from example_dataset.json.

Usage:
    uv run python scripts/upload_dataset.py
"""

import json
import os
import sys

from langsmith import Client

DATASET_FILE = os.path.join(os.path.dirname(__file__), "..", "example_dataset.json")


def main():
    if not os.environ.get("LANGSMITH_API_KEY"):
        print("Error: LANGSMITH_API_KEY environment variable is not set.")
        sys.exit(1)

    with open(DATASET_FILE) as f:
        data = json.load(f)

    dataset_name = data["name"]
    description = data.get("description", "")
    examples = data["examples"]

    client = Client()

    existing = list(client.list_datasets(dataset_name=dataset_name))
    if existing:
        dataset = existing[0]
        print(f"Dataset \"{dataset_name}\" already exists (id={dataset.id})")
        existing_examples = list(client.list_examples(dataset_id=dataset.id))
        if existing_examples:
            print(f"  Already has {len(existing_examples)} examples — skipping upload.")
            print(f"  Delete the dataset in LangSmith first if you want to re-upload.")
            return dataset.id
        print("  Dataset is empty — uploading examples...")
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=description,
        )
        print(f"Created dataset \"{dataset_name}\" (id={dataset.id})")

    client.create_examples(
        dataset_id=dataset.id,
        examples=[
            {
                "inputs": ex["inputs"],
                "outputs": ex["outputs"],
                "metadata": ex.get("metadata"),
            }
            for ex in examples
        ],
    )
    print(f"Uploaded {len(examples)} examples")
    return dataset.id


if __name__ == "__main__":
    dataset_id = main()
    print(f"\nDataset ID: {dataset_id}")
