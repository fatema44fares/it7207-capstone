"""Step 5: evaluate the DEPLOYED outputs on the held-out test set, compare to the baseline,
and check consistency against the saved model.

  python src/evaluate.py --scores predictions/test_scores.csv [--model model/xgboost-model]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)


def m(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p), "precision_1": precision_score(y, p, zero_division=0),
            "recall_1": recall_score(y, p, zero_division=0), "f1_1": f1_score(y, p, zero_division=0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="predictions/test_scores.csv")
    ap.add_argument("--model", default="model/xgboost-model", help="saved model for the consistency check")
    a = ap.parse_args()

    labels = pd.read_csv("data/sagemaker/test_labels.csv")            # row_id, label (same order as input)
    scores = np.loadtxt(a.scores, delimiter=",").reshape(-1)
    assert len(scores) == len(labels), f"{len(scores)} predictions vs {len(labels)} test rows - order/count mismatch!"
    cfg = json.loads(Path("model/selected_config.json").read_text())
    th = cfg["threshold"]
    y = labels["label"].to_numpy()
    pred = (scores >= th).astype(int)

    train_y = pd.read_csv("data/sagemaker/train.csv", header=None).iloc[:, 0]
    majority = int(train_y.mode()[0])
    base_pred = np.full_like(y, majority)

    table = pd.DataFrame([{"model": "Majority-class baseline", **m(y, base_pred)},
                          {"model": f"Deployed XGBoost (threshold {th})", **m(y, pred)}])
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print(f"\nConfusion matrix  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    Path("results").mkdir(exist_ok=True); Path("figures").mkdir(exist_ok=True)
    table.to_csv("results/test_metrics.csv", index=False)
    pd.DataFrame({"row_id": labels["row_id"], "label": y, "score": scores, "predicted": pred}) \
        .to_csv("results/test_predictions_matched.csv", index=False)
    ConfusionMatrixDisplay(cm, display_labels=["No failure (0)", "Failure (1)"]).plot(cmap="Blues", values_format="d")
    plt.title("Deployed model - confusion matrix (test set)")
    plt.tight_layout(); plt.savefig("figures/confusion_matrix_test.png", dpi=150); plt.close()

    # ---- consistency check: deployed scores vs the SAVED model run locally ----
    if Path(a.model).exists():
        import xgboost as xgb
        from common import load_booster
        booster = load_booster(a.model)                                # only load models you created
        X = pd.read_csv("data/sagemaker/test_features.csv", header=None).to_numpy()
        local = booster.predict(xgb.DMatrix(X))
        diff = np.abs(local - scores)
        print(f"\nConsistency: max |cloud - local| score difference = {diff.max():.2e}")
        print("Class disagreements:", int(((local >= th).astype(int) != pred).sum()))
        sample = pd.DataFrame({"row_id": labels["row_id"], "cloud_score": scores, "local_score": local,
                               "abs_diff": diff, "cloud_class": pred, "local_class": (local >= th).astype(int)}).head(6)
        print(sample.to_string(index=False))
        sample.to_csv("results/consistency_first6.csv", index=False)
    else:
        print(f"\n(saved model {a.model} not found - skip consistency check)")


if __name__ == "__main__":
    main()
