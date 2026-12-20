"""Step 4 (recommended): create a SageMaker Model from the SAVED model file and run a
Batch Transform job over input rows (features only, no labels).

Re-running this script is also your "recreate the deployment" demonstration:
it only needs model.tar.gz in S3 (or --model-data) - it never retrains.

Run:  python src/batch_transform.py [--model-data s3://.../model.tar.gz]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import boto3
from sagemaker.model import Model

from aws_common import settings


def run_batch(model_data: str, input_s3: str, out_path: str, n_records: int) -> dict:
    s = settings()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    model = Model(image_uri=s["image"], model_data=model_data, role=s["role"],
                  name=f"ai4i-model-{stamp}", sagemaker_session=s["session"])
    out_s3 = f"s3://{s['bucket']}/{s['prefix']}/batch-output/{stamp}"
    tr = model.transformer(instance_count=1, instance_type=s["instance"], output_path=out_s3,
                           accept="text/csv", assemble_with="Line", strategy="MultiRecord")
    t0 = time.time()
    tr.transform(data=input_s3, content_type="text/csv", split_type="Line", job_name=f"ai4i-batch-{stamp}")
    tr.wait()
    wall = time.time() - t0

    sm = boto3.client("sagemaker", region_name=s["region"])
    d = sm.describe_transform_job(TransformJobName=tr.latest_transform_job.name)
    result = {
        "transform_job_name": tr.latest_transform_job.name,
        "status": d["TransformJobStatus"],
        "instance_type": s["instance"],
        "records": n_records,
        "job_seconds_start_to_end": (d["TransformEndTime"] - d["TransformStartTime"]).total_seconds(),
        "wall_clock_seconds_incl_startup": round(wall, 1),
        "model_data": model_data,
        "output_s3": out_s3,
    }
    # output object = input file name + ".out", same line order as the input
    bkt, key = f"{out_s3}/{Path(input_s3).name}.out".replace("s3://", "").split("/", 1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3", region_name=s["region"]).download_file(bkt, key, out_path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-data")
    ap.add_argument("--input", help="S3 URI of the test features CSV")
    ap.add_argument("--out", default="predictions/test_scores.csv")
    args = ap.parse_args()
    info = json.loads(Path("results/training_job.json").read_text()) if Path("results/training_job.json").exists() else {}
    model_data = args.model_data or info["model_data"]
    input_s3 = args.input or info["test_features_s3"]
    n = sum(1 for _ in open("data/sagemaker/test_features.csv"))
    result = run_batch(model_data, input_s3, args.out, n)
    Path("results").mkdir(exist_ok=True)
    Path("results/batch_job.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Downloaded predictions ->", args.out)


if __name__ == "__main__":
    main()
