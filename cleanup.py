"""Show (and optionally delete) running resources so you can screenshot a clean account.

  python src/cleanup.py                      # just list endpoints / jobs in progress
  python src/cleanup.py --delete-endpoint NAME
"""
from __future__ import annotations

import argparse

import boto3


def listing(sm) -> None:
    eps = sm.list_endpoints()["Endpoints"]
    print("Endpoints:", [(e["EndpointName"], e["EndpointStatus"]) for e in eps] or "NONE")
    for label, call, key, field in [("Training jobs in progress", sm.list_training_jobs, "TrainingJobSummaries", "TrainingJobName"),
                                    ("Transform jobs in progress", sm.list_transform_jobs, "TransformJobSummaries", "TransformJobName")]:
        jobs = call(StatusEquals="InProgress")[key]
        print(f"{label}:", [j[field] for j in jobs] or "NONE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-endpoint")
    a = ap.parse_args()
    sm = boto3.client("sagemaker")
    print("--- before ---"); listing(sm)
    if a.delete_endpoint:
        sm.delete_endpoint(EndpointName=a.delete_endpoint)
        try:
            sm.delete_endpoint_config(EndpointConfigName=a.delete_endpoint)
        except Exception as e:
            print("endpoint config delete skipped:", e)
        print("--- after delete request ---"); listing(sm)


if __name__ == "__main__":
    main()
