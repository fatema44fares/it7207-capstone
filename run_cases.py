"""Run the 6 valid + 4 invalid test cases through the client and save a table.

  python src/run_cases.py --mode endpoint --name <endpoint-name>
  python src/run_cases.py --mode local        # offline check of validation + saved model
  python src/run_cases.py --mode validate-only  # just the input checks (no model needed)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from client import FailureClient
from common import ValidationError, load_preprocessing, validate_and_encode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["endpoint", "local", "validate-only"], default="endpoint")
    ap.add_argument("--name")
    a = ap.parse_args()
    client = None if a.mode == "validate-only" else FailureClient(a.mode, endpoint_name=a.name)
    prep = load_preprocessing()

    rows = []
    for i, c in enumerate(json.loads(Path("examples/valid_cases.json").read_text()), 1):
        try:
            if client:
                out = client.predict(c["input"])
                actual = f"class {out['predicted_class']} (score {out['score']}, {out['model_version']})"
                ok = "accepted"
            else:
                validate_and_encode(c["input"], prep); actual, ok = "accepted by validation", "accepted"
        except ValidationError as e:
            actual, ok = f"REJECTED: {e}", "rejected"
        rows.append({"case": f"valid {i} (row_id {c['row_id']})", "expected": f"accepted; true label {c['true_label']}",
                     "actual": actual, "pass": ok == "accepted"})
    for j, c in enumerate(json.loads(Path("examples/invalid_cases.json").read_text()), 1):
        try:
            validate_and_encode(c["input"], prep)
            actual, passed = "ACCEPTED (bad!)", False
        except ValidationError as e:
            actual, passed = f"rejected before AWS: {e}", True
        rows.append({"case": f"invalid {j}: {c['name']}", "expected": "rejected by client",
                     "actual": actual, "pass": passed})
    table = pd.DataFrame(rows)
    pd.set_option("display.max_colwidth", 90, "display.width", 250)
    print(table.to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/case_results.csv", index=False)


if __name__ == "__main__":
    main()
