"""AWS settings come from environment variables / the notebook role - NEVER hard-code
account IDs, bucket names or role ARNs in files you publish.

  export SM_BUCKET=<your-sandbox-bucket>        (the S3 bucket whose name contains "sandboxbucket")
  export SM_PREFIX=capstone-ai4i                (a folder inside the bucket)
  export SM_ROLE_ARN=<execution-role-arn>       (default: the notebook's own role)
  export AWS_REGION=<approved-region>
  export SM_INSTANCE=ml.m5.xlarge               (the type the course demos use)
  export XGB_VERSION=1.7-1                      (course demos use 1.0-1; either works)
"""
from __future__ import annotations

import os

import boto3
import sagemaker
from sagemaker import image_uris

XGB_VERSION = os.environ.get("XGB_VERSION", "1.7-1")  # container version; pairs with xgboost==1.7.6 locally


def settings() -> dict:
    region = os.environ.get("AWS_REGION") or boto3.Session().region_name
    boto_sess = boto3.Session(region_name=region)
    sess = sagemaker.Session(boto_session=boto_sess)
    bucket = os.environ.get("SM_BUCKET")
    if not bucket:
        try:
            bucket = sess.default_bucket()
        except Exception as e:  # the sandbox may not allow creating the default bucket
            raise SystemExit("Could not use the default SageMaker bucket (%s).\nOpen S3 in the console, copy the name of the bucket that contains 'sandboxbucket' and run:  export SM_BUCKET=<that-name>" % e)
    return {
        "region": region,
        "session": sess,
        "bucket": bucket,
        "prefix": os.environ.get("SM_PREFIX", "capstone-ai4i"),
        "role": os.environ.get("SM_ROLE_ARN") or sagemaker.get_execution_role(sagemaker_session=sess),
        "instance": os.environ.get("SM_INSTANCE", "ml.m5.xlarge"),
        "image": image_uris.retrieve("xgboost", region, XGB_VERSION),
    }
