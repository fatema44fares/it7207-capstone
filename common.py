"""Shared constants and the input-validation / preprocessing logic.

The SAME functions are used by the data-preparation script, the client and the
tests, so training and inference can never disagree about feature order.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

MODEL_VERSION = "v1.0"
SEED = 42
TARGET = "Machine failure"

# Order matters: this IS the feature order the model is trained on.
FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
TYPE_MAP = {"L": 0, "M": 1, "H": 2}  # ordinal: product quality variant L < M < H

# Friendly field names a technician/client uses -> dataset column names.
RAW_FIELDS = {
    "type": "Type",
    "air_temp_k": "Air temperature [K]",
    "process_temp_k": "Process temperature [K]",
    "rpm": "Rotational speed [rpm]",
    "torque_nm": "Torque [Nm]",
    "tool_wear_min": "Tool wear [min]",
}
UNITS = {
    "type": "L, M or H",
    "air_temp_k": "Kelvin",
    "process_temp_k": "Kelvin",
    "rpm": "rpm",
    "torque_nm": "Nm",
    "tool_wear_min": "minutes",
}
# Simple physical sanity checks (minimum allowed value, exclusive for temperatures).
MIN_VALUE = {
    "air_temp_k": ("> 0", lambda v: v > 0),
    "process_temp_k": ("> 0", lambda v: v > 0),
    "rpm": (">= 0", lambda v: v >= 0),
    "torque_nm": (">= 0", lambda v: v >= 0),
    "tool_wear_min": (">= 0", lambda v: v >= 0),
}


class ValidationError(ValueError):
    """Raised when a raw reading cannot be sent to the model."""


def load_preprocessing(path: str | Path = "model/preprocessing.json") -> dict:
    with open(path) as f:
        return json.load(f)


def validate_and_encode(record: dict, prep: dict | None = None) -> list[float]:
    """Check one raw reading and return the feature vector in model order."""
    type_map = prep["type_map"] if prep else TYPE_MAP

    missing = [k for k in RAW_FIELDS if k not in record or record[k] in (None, "")]
    if missing:
        raise ValidationError(f"Missing field(s): {', '.join(missing)}")

    t = str(record["type"]).strip().upper()
    if t not in type_map:
        raise ValidationError(f"Unsupported Type '{record['type']}'. Use one of {sorted(type_map)}")
    values = [float(type_map[t])]

    for key in list(RAW_FIELDS)[1:]:
        raw = record[key]
        if isinstance(raw, bool):
            raise ValidationError(f"{key} must be a number, got a boolean")
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValidationError(f"{key} must be numeric, got '{raw}'") from None
        if not math.isfinite(v):
            raise ValidationError(f"{key} must be a finite number, got '{raw}'")
        rule_text, rule = MIN_VALUE[key]
        if not rule(v):
            raise ValidationError(f"{key} must be {rule_text} ({UNITS[key]}), got {v}")
        values.append(v)
    return values


def load_booster(path: str):
    """Load a saved XGBoost model. Only load model files you created yourself."""
    import xgboost as xgb
    booster = xgb.Booster()
    try:
        booster.load_model(path)
    except Exception:
        import pickle
        with open(path, "rb") as f:   # older SageMaker containers (e.g. 1.0-1) store a pickled Booster
            booster = pickle.load(f)
    return booster
