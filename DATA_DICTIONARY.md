# Data dictionary

| Column used | Role | Unit / values | Notes |
|---|---|---|---|
| Type | input | L, M, H | Product quality variant. Encoded L=0, M=1, H=2 (saved in `model/preprocessing.json`) |
| Air temperature [K] | input | Kelvin | Must be finite and > 0 |
| Process temperature [K] | input | Kelvin | Must be finite and > 0 |
| Rotational speed [rpm] | input | rpm | Must be finite and >= 0 |
| Torque [Nm] | input | Newton-metres | Must be finite and >= 0 |
| Tool wear [min] | input | minutes | Must be finite and >= 0 |
| Machine failure | **target** | 0 = no failure, 1 = failure | Never used as an input |

Not used: UDI, Product ID (identifiers); TWF, HDF, PWF, OSF, RNF (failure-mode columns that reveal the answer).

Client field names -> columns: `type`, `air_temp_k`, `process_temp_k`, `rpm`, `torque_nm`, `tool_wear_min`.
Feature order sent to the model: Type, Air temp, Process temp, Rotational speed, Torque, Tool wear.
