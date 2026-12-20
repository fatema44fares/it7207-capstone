"""Optional: real-time endpoint instead of (or as well as) batch.
DELETE the endpoint when finished.

  python src/endpoint.py deploy          # creates the endpoint, prints its name
  python src/endpoint.py time NAME       # times 10 single requests
  python src/endpoint.py delete NAME     # deletes endpoint + endpoint config
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import boto3
from sagemaker.deserializers import CSVDeserializer
from sagemaker.model import Model
from sagemaker.serializers import CSVSerializer

from aws_common import settings


def deploy() -> None:
    s = settings()
    info = json.loads(Path("results/training_job.json").read_text())
    name = "ai4i-endpoint-" + time.strftime("%Y%m%d-%H%M%S")
    model = Model(image_uri=s["image"], model_data=info["model_data"], role=s["role"],
                  name=name, sagemaker_session=s["session"])
    t0 = time.time()
    model.deploy(initial_instance_count=1, instance_type=s["instance"], endpoint_name=name,
                 serializer=CSVSerializer(), deserializer=CSVDeserializer())
    print(f"ENDPOINT NAME: {name}  (deploy took {time.time() - t0:.0f}s)")


def time_requests(name: str) -> None:
    rt = boto3.client("sagemaker-runtime")
    line = open("data/sagemaker/test_features.csv").readline().strip()
    times = []
    for _ in range(10):
        t0 = time.time()
        r = rt.invoke_endpoint(EndpointName=name, ContentType="text/csv", Body=line)
        r["Body"].read()
        times.append((time.time() - t0) * 1000)
    print("request times (ms):", [round(t, 1) for t in times])
    print(f"median {statistics.median(times):.1f} ms | first request {times[0]:.1f} ms")


def delete(name: str) -> None:
    sm = boto3.client("sagemaker")
    sm.delete_endpoint(EndpointName=name)
    try:
        sm.delete_endpoint_config(EndpointConfigName=name)
    except Exception as e:  # config name may differ
        print("config delete skipped:", e)
    print("Deleted", name)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "deploy":
        deploy()
    elif cmd == "time":
        time_requests(sys.argv[2])
    elif cmd == "delete":
        delete(sys.argv[2])
    else:
        print(__doc__)
