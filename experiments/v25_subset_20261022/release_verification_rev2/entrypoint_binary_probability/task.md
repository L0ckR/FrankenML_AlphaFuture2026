# Synthetic functional transfer task

Binary classification. Predict the probability of outcome = 1. Positive class: 1.

Primary metric: ROC_AUC.
Target: `outcome`. Identifier: `sample_key`.
Input files, relative to this document:
- `data/train.csv`
- `data/test.csv`
- `data/data_dictionary.csv`
- `data/sample_submission.csv`

Write `submission.csv` with exactly columns `sample_key,outcome`, matching test row order. Predictions must be finite. Test targets are unavailable.
