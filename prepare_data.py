"""Step 1: inspect the data, split it (70/15/15, stratified, fixed seed) and write
SageMaker-ready files plus the saved preprocessing settings.

Run from the project root:  python src/prepare_data.py --csv data/ai4i2020.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from common import (FEATURE_COLUMNS, MODEL_VERSION, RAW_FIELDS, SEED, TARGET,
                    TYPE_MAP, UNITS)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/ai4i2020.csv")
    args = ap.parse_args()
    csv = Path(args.csv)
    for d in ["data/splits", "data/sagemaker", "model", "examples", "results", "figures"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # ---- dataset fingerprint (put this in your README) ----
    checksum = sha256(csv)
    Path("data/dataset_checksum.txt").write_text(f"SHA256  {checksum}  {csv.name}\n")
    print("SHA256:", checksum)

    # ---- inspect ----
    df = pd.read_csv(csv)
    print("\nShape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nDuplicate rows (all columns):", int(df.duplicated().sum()))
    print("Duplicate rows (6 inputs + target):",
          int(df[FEATURE_COLUMNS + [TARGET]].duplicated().sum()))
    counts = df[TARGET].value_counts().sort_index()
    print("\nClass distribution:\n", counts, "\nFailure rate: %.2f%%" % (100 * counts.get(1, 0) / len(df)))

    # ---- two labelled plots ----
    ax = counts.rename({0: "No failure (0)", 1: "Failure (1)"}).plot(kind="bar", rot=0, color=["#4c72b0", "#c44e52"])
    ax.set_title("Class distribution of Machine failure")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of records")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout(); plt.savefig("figures/plot1_class_distribution.png", dpi=150); plt.close()

    for label, name, colour in [(0, "No failure", "#4c72b0"), (1, "Failure", "#c44e52")]:
        plt.hist(df.loc[df[TARGET] == label, "Tool wear [min]"], bins=30, alpha=0.6,
                 density=True, label=name, color=colour)
    plt.title("Tool wear by outcome (normalised)")
    plt.xlabel("Tool wear [min]"); plt.ylabel("Density"); plt.legend()
    plt.tight_layout(); plt.savefig("figures/plot2_tool_wear_by_class.png", dpi=150); plt.close()

    # ---- features / target (only the six inputs) ----
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET].copy()

    # ---- reproducible stratified 70/15/15 split ----
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    splits = {"train": (X_tr, y_tr), "validation": (X_va, y_va), "test": (X_te, y_te)}

    rows = []
    for name, (Xs, ys) in splits.items():
        c = ys.value_counts().sort_index()
        rows.append({"split": name, "rows": len(ys), "class_0": int(c.get(0, 0)), "class_1": int(c.get(1, 0))})
    summary = pd.DataFrame(rows)
    print("\nSplit summary:\n", summary.to_string(index=False))
    summary.to_csv("results/split_summary.csv", index=False)

    # ---- preprocessing (Type -> number). No learned scaler is needed for XGBoost,
    # so nothing has to be fitted on the training data; the mapping is fixed and saved. ----
    def encode(Xs: pd.DataFrame) -> pd.DataFrame:
        out = Xs.copy()
        out["Type"] = out["Type"].map(TYPE_MAP)
        assert out.notna().all().all(), "Unexpected Type value found"
        return out[FEATURE_COLUMNS]

    for name, (Xs, ys) in splits.items():
        raw = Xs.copy(); raw.insert(0, "row_id", Xs.index); raw[TARGET] = ys.values
        raw.to_csv(f"data/splits/{name}_raw.csv", index=False)

    # SageMaker XGBoost CSV format: label FIRST, no header.
    for name in ["train", "validation"]:
        Xs, ys = splits[name]
        enc = encode(Xs); enc.insert(0, "label", ys.values)
        enc.to_csv(f"data/sagemaker/{name}.csv", header=False, index=False)
    # Test inputs for inference: features only, NO label, no header, same row order as test_labels.csv
    Xte_enc = encode(X_te)
    Xte_enc.to_csv("data/sagemaker/test_features.csv", header=False, index=False)
    pd.DataFrame({"row_id": X_te.index, "label": y_te.values}).to_csv("data/sagemaker/test_labels.csv", index=False)

    prep = {
        "model_version": MODEL_VERSION,
        "feature_order": FEATURE_COLUMNS,
        "type_map": TYPE_MAP,
        "units": {RAW_FIELDS[k]: u for k, u in UNITS.items()},
        "raw_field_names": RAW_FIELDS,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "stratified": True, "seed": SEED},
        "scaler": None,
        "dataset_sha256": checksum,
    }
    Path("model/preprocessing.json").write_text(json.dumps(prep, indent=2))

    # ---- example inputs for the client tests: 3 failure + 3 normal rows from the TEST split ----
    te = pd.read_csv("data/splits/test_raw.csv")
    picks = pd.concat([te[te[TARGET] == 1].head(3), te[te[TARGET] == 0].head(3)])
    cases = []
    for _, r in picks.iterrows():
        case = {k: (r[col] if k == "type" else float(r[col])) for k, col in RAW_FIELDS.items()}
        cases.append({"row_id": int(r["row_id"]), "input": case, "true_label": int(r[TARGET])})
    Path("examples/valid_cases.json").write_text(json.dumps(cases, indent=2))
    print("\nDone. Files written to data/, model/, examples/, results/, figures/")


if __name__ == "__main__":
    main()
