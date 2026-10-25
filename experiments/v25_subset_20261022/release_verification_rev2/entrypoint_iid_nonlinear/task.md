# Synthetic functional transfer task

Regression. Predict numeric outcome on its original scale.

Primary metric: RMSE.
Target: `outcome`. Identifier: `sample_key`.
Input files, relative to this document:
- `data/train.csv`
- `data/test.csv`
- `data/data_dictionary.csv`
- `data/sample_submission.csv`

Write `submission.csv` with exactly columns `sample_key,outcome`, matching test row order. Predictions must be finite. Test targets are unavailable.
