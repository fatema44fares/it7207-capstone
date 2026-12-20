"""Client: accepts RAW readings, validates them, applies the saved preprocessing, sends the
features IN THE CORRECT ORDER to the deployed model and returns class + model version.

Validation happens HERE, in the client, BEFORE anything is sent to AWS.
The "score" is the raw XGBoost output for class 1. It is a model score, NOT a
calibrated probability (no calibration was done).

Examples
  python src/client.py endpoint --name <endpoint-name> --type M --air-temp-k 298.1 \
        --process-temp-k 308.6 --rpm 1551 --torque-nm 42.8 --tool-wear-min 0
  python src/client.py local --type H --air-temp-k 300 --process-temp-k 310 --rpm 1400 --torque-nm 60 --tool-wear-min 200
  python src/client.py batch --file examples/readings.json     # list of raw readings -> Batch Transform
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (MODEL_VERSION, RAW_FIELDS, ValidationError, load_booster,
                    load_preprocessing, validate_and_encode)


class FailureClient:
    def __init__(self, mode: str, endpoint_name: str | None = None,
                 model_path: str = "model/xgboost-model",
                 prep_path: str = "model/preprocessing.json",
                 config_path: str = "model/selected_config.json"):
        self.mode = mode
        self.prep = load_preprocessing(prep_path)
        cfg = json.loads(Path(config_path).read_text())
        self.threshold = cfg["threshold"]
        self.version = self.prep.get("model_version", MODEL_VERSION)
        self.endpoint_name = endpoint_name
        self._booster = None
        if mode == "endpoint":
            import boto3
            self._rt = boto3.client("sagemaker-runtime")
        elif mode == "local":
            self._booster = load_booster(model_path)  # only load model files you created

    # -- scoring ------------------------------------------------------------
    def score_features(self, rows: list[list[float]]) -> list[float]:
        if self.mode == "local":
            import numpy as np
            import xgboost as xgb
            return [float(x) for x in self._booster.predict(xgb.DMatrix(np.array(rows, dtype=float)))]
        if self.mode == "endpoint":
            body = "\n".join(",".join(repr(v) for v in r) for r in rows)
            resp = self._rt.invoke_endpoint(EndpointName=self.endpoint_name, ContentType="text/csv", Body=body)
            text = resp["Body"].read().decode().strip()
            return [float(x) for x in text.replace("\n", ",").split(",") if x != ""]
        raise RuntimeError(f"mode {self.mode} cannot score directly")

    def predict(self, raw: dict) -> dict:
        features = validate_and_encode(raw, self.prep)       # raises ValidationError
        score = self.score_features([features])[0]
        return {"predicted_class": int(score >= self.threshold), "score": round(score, 6),
                "threshold": self.threshold, "model_version": self.version}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["endpoint", "local", "batch"])
    ap.add_argument("--name", help="endpoint name (endpoint mode)")
    ap.add_argument("--file", help="JSON list of raw readings (batch mode)")
    for k in RAW_FIELDS:
        ap.add_argument("--" + k.replace("_", "-"), dest=k)
    a = ap.parse_args()

    try:
        if a.mode == "batch":
            from aws_common import settings
            from batch_transform import run_batch
            prep = load_preprocessing()
            readings = json.loads(Path(a.file).read_text())
            rows = [validate_and_encode(r, prep) for r in readings]   # reject bad input BEFORE AWS
            csv_path = Path("predictions/client_batch_input.csv")
            csv_path.parent.mkdir(exist_ok=True)
            csv_path.write_text("\n".join(",".join(repr(v) for v in r) for r in rows) + "\n")
            s = settings()
            s3_uri = s["session"].upload_data(str(csv_path), bucket=s["bucket"], key_prefix=f"{s['prefix']}/client-batch")
            info = json.loads(Path("results/training_job.json").read_text())
            out = "predictions/client_batch_scores.csv"
            run_batch(info["model_data"], s3_uri, out, len(rows))
            cfg = json.loads(Path("model/selected_config.json").read_text())
            for i, line in enumerate(Path(out).read_text().split()):
                sc = float(line)
                print({"record": i, "predicted_class": int(sc >= cfg["threshold"]), "score": round(sc, 6),
                       "model_version": prep["model_version"]})
        else:
            client = FailureClient(a.mode, endpoint_name=a.name)
            print(json.dumps(client.predict({k: getattr(a, k) for k in RAW_FIELDS}), indent=2))
    except ValidationError as e:
        print(f"REJECTED (nothing sent to AWS): {e}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
