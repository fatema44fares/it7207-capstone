"""Step 2: majority-class baseline, main XGBoost model, ONE controlled change
(classification threshold), compared fairly on the VALIDATION set only.
The test set is never touched here.

Run:  python src/experiments.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from common import MODEL_VERSION, SEED

HYPERPARAMS = {"objective": "binary:logistic", "num_round": 100, "max_depth": 4, "eta": 0.2, "seed": SEED}


def load(name: str):
    df = pd.read_csv(f"data/sagemaker/{name}.csv", header=None)
    return df.iloc[:, 1:].to_numpy(), df.iloc[:, 0].to_numpy()


def metrics(y, pred) -> dict:
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_1": precision_score(y, pred, zero_division=0),
        "recall_1": recall_score(y, pred, zero_division=0),
        "f1_1": f1_score(y, pred, zero_division=0),
    }


def main() -> None:
    Xtr, ytr = load("train")
    Xva, yva = load("validation")
    rows = []

    # 1) majority-class baseline
    t0 = time.time()
    base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
    rows.append({"model": "Majority-class baseline", "threshold": "-", "runtime_s": time.time() - t0,
                 **metrics(yva, base.predict(Xva))})

    # 2) main classifier (same settings as the later SageMaker training job)
    t0 = time.time()
    clf = XGBClassifier(objective=HYPERPARAMS["objective"], n_estimators=HYPERPARAMS["num_round"],
                        max_depth=HYPERPARAMS["max_depth"], learning_rate=HYPERPARAMS["eta"],
                        random_state=SEED, eval_metric="logloss", n_jobs=2)
    clf.fit(Xtr, ytr)
    runtime = time.time() - t0
    p_va = clf.predict_proba(Xva)[:, 1]
    rows.append({"model": "XGBoost (original)", "threshold": 0.5, "runtime_s": runtime,
                 **metrics(yva, (p_va >= 0.5).astype(int))})

    # 3) the ONE controlled change: choose the threshold that maximises validation F1
    sweep = []
    for th in np.round(np.arange(0.05, 0.96, 0.05), 2):
        sweep.append((float(th), f1_score(yva, (p_va >= th).astype(int), zero_division=0)))
    best_f1 = max(f for _, f in sweep)
    best_th = min((t for t, f in sweep if f == best_f1), key=lambda t: abs(t - 0.5))  # tie -> closest to 0.5
    rows.append({"model": "XGBoost (threshold change)", "threshold": best_th, "runtime_s": runtime,
                 **metrics(yva, (p_va >= best_th).astype(int))})

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/validation_comparison.csv", index=False)
    pd.DataFrame(sweep, columns=["threshold", "val_f1"]).to_csv("results/threshold_sweep.csv", index=False)

    # select final: keep the change only if it really improved validation F1
    changed = rows[2]["f1_1"] > rows[1]["f1_1"]
    final_th = best_th if changed else 0.5
    config = {
        "model_version": MODEL_VERSION,
        "hyperparameters": HYPERPARAMS,
        "threshold": final_th,
        "selected": "threshold change" if changed else "original (threshold 0.5)",
        "change_made": "classification threshold tuned on validation F1 (test set not used)",
        "val_f1_original": rows[1]["f1_1"],
        "val_f1_changed": rows[2]["f1_1"],
    }
    Path("model/selected_config.json").write_text(json.dumps(config, indent=2))
    print("\nSelected:", config["selected"], "| threshold =", final_th)
    print("Wrote model/selected_config.json and results/validation_comparison.csv")


if __name__ == "__main__":
    main()
