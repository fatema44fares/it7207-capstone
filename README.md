# Workshop Equipment Failure Predictor (AWS SageMaker prototype)
Cloud ML Fundamentals capstone (IT7207) - Bahrain Polytechnic.
A technician enters six machine readings and gets a predicted failure class (0 = no failure, 1 = failure)
from a model hosted on Amazon SageMaker.
> Release / commit matching my Moodle submission: `<fill after GitHub upload>`
## Dataset
UCI AI4I 2020 Predictive Maintenance Dataset - DOI 10.24432/C5HS5C - licence CC BY 4.0
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
10,000 synthetic records. Target: `Machine failure` (1 = failure). It does not predict failure days ahead.
File used: `ai4i2020.csv` - SHA256: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
Inputs used (6): Type (L/M/H), Air temperature [K], Process temperature [K], Rotational speed [rpm],
Torque [Nm], Tool wear [min]. Excluded: UDI, Product ID, TWF, HDF, PWF, OSF, RNF (identifiers / failure-mode
columns that would leak the answer). See `DATA_DICTIONARY.md`.
## Environment
Python 3.10.20, kernel `python3`, packages: see `requirements.txt`.
Versions used: pandas 2.3.3, scikit-learn 1.7.2, xgboost 1.7.6, sagemaker 2.189.0, boto3 1.44.21, matplotlib 3.10.9.
SageMaker built-in XGBoost container version 1.7-1.
## Configuration (no secrets in the repo)
```bash
export AWS_REGION=us-east-1
export SM_BUCKET=<sandbox-bucket>          # the S3 bucket whose name contains 'sandboxbucket'
export SM_PREFIX=capstone-ai4i
export SM_ROLE_ARN=<execution-role-arn>    # optional inside SageMaker, it uses the notebook role
export SM_INSTANCE=ml.m5.xlarge            # instance type used in the course demos
export XGB_VERSION=1.7-1                   # SageMaker XGBoost container
```
## How to run (from the project root)
```bash
pip install -r requirements.txt
# 1. ai4i2020.csv in data/
python src/prepare_data.py --csv data/ai4i2020.csv   # checks, plots, 70/15/15 split, preprocessing.json
python src/experiments.py                              # baseline vs XGBoost vs threshold change (validation only)
python src/sagemaker_train.py                          # SageMaker training job + saves model/xgboost-model
python src/batch_transform.py                          # creates SageMaker Model, runs Batch Transform on test set
python src/evaluate.py                                 # metrics, confusion matrix, consistency check
python src/run_cases.py --mode local                   # 6 valid + 4 invalid client cases
pytest -q                                              # unit tests for input validation
python src/cleanup.py                                  # list / delete leftover resources
```
Client example: `python src/client.py local --type M --air-temp-k 298.1 --process-temp-k 308.6 --rpm 1551 --torque-nm 42.8 --tool-wear-min 0`
## Prediction example
```json
{
  "predicted_class": 0,
  "score": 8.1e-05,
  "threshold": 0.3,
  "model_version": "v1.0"
}
```
## Results (held-out test set, from the DEPLOYED Batch Transform output)
| Model | Accuracy | Precision (1) | Recall (1) | F1 (1) |
|---|---|---|---|---|
| Majority-class baseline | 0.9660 | 0.0000 | 0.0000 | 0.0000 |
| XGBoost (deployed) | 0.9827 | 0.7551 | 0.7255 | 0.7400 |
Confusion matrix: 1437 / 12 / 14 / 37. Training time 99 s (164.6 s wall clock including startup), model size 0.037 MB, batch job 1500 records in 98.6 s (272.0 s wall clock including startup).
## Model and limits
- Saved model, preprocessing, feature order, threshold, dependency versions and model version `v1.0` live in `model/`.
- The score is a raw XGBoost output, not a calibrated probability.
- Dataset limitation: synthetic data and a random split; related records can sit in train and test, so scores may be optimistic for real equipment.
- Prototype limitation: batch-only inference (no live per-request endpoint), no authentication, basic numeric range checks on the client, one small CPU model, and a raw XGBoost score rather than a calibrated probability.
## Cleanup
No endpoints were running after use — deployment used Batch Transform, which terminates its compute instances when the job completes. `cleanup.py` could not list endpoints because the sandbox role lacks `sagemaker:ListEndpoints`; absence of endpoints was verified in the SageMaker console (0 endpoints InService, 0 Batch Transform jobs InService). Kept in S3: model.tar.gz, train/validation/test CSVs, and the Batch Transform output, for reproducibility and audit. Files were exported before End Lab.
## Acknowledgements
Built on the SageMaker XGBoost workflow from the course labs (adapted, not copied). 