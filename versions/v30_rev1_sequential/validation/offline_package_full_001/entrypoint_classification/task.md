# Synthetic offline entrypoint check
Classification. Predict original string class labels, not probabilities. Primary metric: Macro F1.
Target: `outcome`. Identifier: `sample_key`.
Input files:
- `data/train.csv`
- `data/test.csv`
- `data/data_dictionary.csv`
- `data/sample_submission.csv`
Write `submission.csv`, exactly columns sample_key,outcome, matching test row order. Test targets are unavailable.
