"""Run with:  pytest -q      (from the project root, after running prepare_data.py)"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import FEATURE_COLUMNS, ValidationError, validate_and_encode  # noqa: E402

GOOD = {"type": "M", "air_temp_k": 298.1, "process_temp_k": 308.6, "rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0}


def test_feature_order_and_encoding():
    assert validate_and_encode(GOOD) == [1.0, 298.1, 308.6, 1551.0, 42.8, 0.0]
    assert len(FEATURE_COLUMNS) == 6
    assert validate_and_encode({**GOOD, "type": "l"})[0] == 0.0   # case-insensitive
    assert validate_and_encode({**GOOD, "type": "H"})[0] == 2.0


def test_numeric_strings_are_accepted():
    assert validate_and_encode({**GOOD, "rpm": "1551"})[3] == 1551.0


def test_missing_field():
    bad = dict(GOOD); bad.pop("torque_nm")
    with pytest.raises(ValidationError):
        validate_and_encode(bad)


def test_unsupported_type():
    with pytest.raises(ValidationError):
        validate_and_encode({**GOOD, "type": "X"})


@pytest.mark.parametrize("value", ["abc", None, "", [1], True])
def test_non_numeric(value):
    with pytest.raises(ValidationError):
        validate_and_encode({**GOOD, "rpm": value})


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", math.inf, math.nan])
def test_non_finite(value):
    with pytest.raises(ValidationError):
        validate_and_encode({**GOOD, "torque_nm": value})


def test_negative_values_rejected():
    with pytest.raises(ValidationError):
        validate_and_encode({**GOOD, "tool_wear_min": -5})


def test_example_invalid_cases_file_all_rejected():
    cases = json.loads((Path(__file__).resolve().parents[1] / "examples" / "invalid_cases.json").read_text())
    assert len(cases) == 4
    for c in cases:
        with pytest.raises(ValidationError):
            validate_and_encode(c["input"])
