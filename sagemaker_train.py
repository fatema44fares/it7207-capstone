"""Step 3: upload prepared data to S3 and run a small SageMaker training job
with the built-in XGBoost container. Saves job details + downloads the model.

Run:  python src/sagemaker_train.py
"""
from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import boto3
from sagemaker.estimator import Estimator
from sagemaker.inputs import TrainingInput

from aws_common import settings


def main() -> None:
    s = settings()
    sess, bucket, prefix = s["session"], s["bucket"], s["prefix"]
    config = json.loads(Path("model/selected_config.json").read_text())

    train_s3 = sess.upload_data("data/sagemaker/train.csv", bucket=bucket, key_prefix=f"{prefix}/data/train")
    val_s3 = sess.upload_data("data/sagemaker/validation.csv", bucket=bucket, key_prefix=f"{prefix}/data/validation")
    test_s3 = sess.upload_data("data/sagemaker/test_features.csv", bucket=bucket, key_prefix=f"{prefix}/data/test")
    print("Uploaded:", train_s3, val_s3, test_s3, sep="\n  ")

    est = Estimator(
        image_uri=s["image"], role=s["role"], instance_count=1, instance_type=s["instance"],
        output_path=f"s3://{bucket}/{prefix}/output", sagemaker_session=sess,
        base_job_name="ai4i-xgb", hyperparameters=config["hyperparameters"],
    )
    t0 = time.time()
    est.fit({"train": TrainingInput(train_s3, content_type="text/csv"),
             "validation": TrainingInput(val_s3, content_type="text/csv")})
    wall = time.time() - t0

    desc = est.latest_training_job.describe()
    info = {
        "training_job_name": est.latest_training_job.name,
        "status": desc["TrainingJobStatus"],
        "instance_type": s["instance"],
        "container": f"xgboost {s['image'].split(':')[-1]}",
        "training_time_seconds": desc.get("TrainingTimeInSeconds"),
        "billable_time_seconds": desc.get("BillableTimeInSeconds"),
        "wall_clock_seconds_incl_startup": round(wall, 1),
        "model_data": est.model_data,          # s3://.../model.tar.gz
        "test_features_s3": test_s3,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/training_job.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

    # download + unpack the saved model so we can use it locally for the consistency check
    bkt, key = est.model_data.replace("s3://", "").split("/", 1)
    Path("model").mkdir(exist_ok=True)
    boto3.client("s3", region_name=s["region"]).download_file(bkt, key, "model/model.tar.gz")
    with tarfile.open("model/model.tar.gz") as tar:
        tar.extractall("model")  # only unpack a model YOU created
    size_mb = Path("model/model.tar.gz").stat().st_size / 1e6
    print(f"Saved model/model.tar.gz ({size_mb:.3f} MB) and model/xgboost-model")


if __name__ == "__main__":
    main()
