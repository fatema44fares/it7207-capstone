# Model description and limits
- Model: XGBoost binary classifier (SageMaker built-in container 1.7-1), small CPU instance. Version `v1.0`.
- Input: six workshop readings. **Output:** class 0/1 and a raw model score (not a calibrated probability).
- Baseline: majority class (always "no failure").
- Controlled change: classification threshold chosen on the validation set; test set untouched until final evaluation.
- Limits: synthetic data; random split may leak related records; prototype validates ranges only simply; batch/endpoint
