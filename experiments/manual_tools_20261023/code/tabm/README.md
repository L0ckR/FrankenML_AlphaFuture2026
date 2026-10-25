# TabM CPU study adapter

This is an isolated experimental adapter, not a change to V28 or its frozen benchmark. No real task was trained while preparing it. Synthetic tests exercise data handling, actual tiny CPU fits, per-head loss/probability averaging, early stopping and complete fixed-epoch refit.

The original source, README and Apache-2.0 license are preserved under `vendor/`, pinned to official Yandex Research commit `28e47ae301c92ec37787dde1ce923a0793f405b4`. `vendor/tabm_optional.py` differs only in making `rtdl_num_embeddings` optional. Basic TabM remains unchanged; requesting numerical embeddings without that package raises an explicit error. The exact patch and its provenance are saved alongside the original. No optional package is installed or downloaded at runtime.

Run using the existing main interpreter with the separately installed CPU Torch environment:

```sh
PYTHONPATH=/tmp/frankenml_tabm_runtime:/tmp/frankenml_tabm_study /home/lockr/projects/FrankenML_AlphaFuture2026/.venv/bin/python your_runner.py
```

The caller must seal the adapter, `vendor/tabm_optional.py`, `vendor/compatibility_provenance.json` and runtime dependencies. Torch was tested as `2.5.1+cpu`. The main repository environment is not modified. A process watchdog remains necessary for a hard OS deadline: this adapter checks its absolute monotonic deadline between preprocessing phases and CPU batches. A running PyTorch kernel cannot be interrupted safely in Python. Fit reserves up to30seconds, at most5% of its remaining budget, for prediction. The caller passes the same absolute deadline to fitting and prediction.

```python
from tabm_adapter import TabMAdapter
model = TabMAdapter('regression', 'rmse', seconds=600, threads=8, seed=20261028)
model.fit(X_train, y_train, X_valid, y_valid, deadline=absolute_monotonic_deadline)
prediction = model.predict(X_future, deadline=absolute_monotonic_deadline)
print(model.metadata_)
```

Classification returns a probability matrix in `model.classes_` order. It uses per-head cross entropy during training, then averages each head's softmax probabilities. Regression standardizes the target using training mean/scale and reverses that transformation before validation scoring and prediction. The best **completed** validation checkpoint is restored; a partial epoch or incomplete validation cannot replace it. A deadline before any valid trained checkpoint raises, without publishing a prior or untrained prediction.

For an independently selected training duration, `model.fit_fixed(X_train, y_train, epochs=N, deadline=...)` receives no validation data at all. It requires all N epochs to complete and raises if interrupted; only complete fixed-epoch fits report `full_refit=True`. Increase `TabMConfig(max_epochs=...)` if the predeclared N exceeds1000. This method does not choose N or decide which data may enter a refit; that remains the experiment's responsibility.

The classification benchmark hook is:

```python
fit_predict(train_X, train_y, valid_X, valid_y, predict_X,
            n_classes=K, seed=seed, threads=threads,
            deadline=absolute_monotonic_deadline, sample_weight=weights)
# -> {'prediction': ndarray[N,K], 'metadata': dict}
```

Labels for this hook must already be encoded0..K-1 and every declared class must occur in training. Its early-stopping metric is macro-F1 across all declared classes. Optional sample weights affect training loss only. General class API supports RMSE/MSE/MAE/R2 or macro-F1/accuracy/log-loss/ROC-AUC.

Preprocessing is fitted on training rows only: median imputation, Gaussian quantile transform by default, numerical missing indicators, and bounded categorical vocabularies. Missing categories have code1; unseen and truncated rare categories code0. Category values retain type distinctions. Column order/schema must match. Text values are treated as categories, **not** as a semantic text model. High-cardinality truncation is disclosed in metadata. Numerical inputs may contain missing values and infinities.

The predeclared CPU recipe uses16 heads, width128,3 blocks, dropout0.1, batch256, inference batch512, AdamW learning-rate0.002/weight-decay0.0003, gradient clip1, patience12 and at most1000 epochs. The upstream default has32 heads and width512. Therefore this is a CPU-adapted basic TabM reference, not a reproduction of the paper's strongest numerical-embedding setup or a SOTA claim. No dataset-specific hyperparameters or labels informed this recipe.

Before integration into an agent, compare it under the same training-only validation protocol and wall budget as tree references. Keep holdout scores independent, retain timeout/failure outcomes, and report the cost of complete refitting. A tiny functional test does not establish quality or throughput on the original tasks.
