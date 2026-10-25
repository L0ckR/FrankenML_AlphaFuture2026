The pilot tests two additions against a strong historical CatBoost control, using only the 35,000-row agent training table. The current eight hourly runs, their predictions, and external period-5/6 labels are outside this experiment.

The three predeclared methods are CatBoost with strictly historical target residual/trend features; the same model plus learned reconstruction of two missing input features; and basic CPU TabM with the control's history/residual representation. The CatBoost settings are anchored in the earlier strong v16 recipe. This is not a claim that the current implementation exactly reproduces its old score: the seed, available periods, thread budget and saved generic encoder differ. The history/trend control is deliberately not advertised as a new discovery.

The two development windows are periods <2→2 and <3→3. The last window is <4→4. Its model fits never receive period-4 labels: each method's final number of trees/epochs is the ceiling of its two development best-round counts. Incomplete development prevents that method's final fit. All three hypotheses and a fixed 50/50 CatBoost–TabM blend are specified before fitting. This is a small, multiple-hypothesis diagnostic study on historically exposed labels, not a fresh independent benchmark.

Each of nine workers has a 600-second external wall deadline, eight CPU threads and a sampled aggregate process-tree RSS limit of 24 GiB. The imputation arm's two extra feature-model fits are included in its same deadline and counted separately. Completed final refits must reach the locked tree/epoch count; a timeout remains a failure. No search, random retries, pseudolabels or external training rows are used. Root's queue must wait for all hourly workers to exit before launching this pilot.

`freeze` copies and hashes the exact source archive, adapter/vendor files and per-window training inputs. `run` is exclusive and preserves failed attempts; `summarize` opens the training-derived evaluation arrays only after all nine terminal receipts. The external supervisor is responsible for CPU affinity. The memory limit is best-effort sampled RSS; an allocation can briefly exceed it between polls.

```bash
python benchmark_regression.py freeze --output NEW_STUDY_DIR \
  --archive EXACT_V28_ZIP --archive-sha256 c0c40d26978e544e15a7f5897478256ab054e8549ab106c2e03f8275c7efeee3 \
  --train-csv ORIGINAL_DIAGNOSTIC_CASE/data/train.csv \
  --dictionary ORIGINAL_DIAGNOSTIC_CASE/data/data_dictionary.csv \
  --task ORIGINAL_DIAGNOSTIC_CASE/task.md \
  --tabm-dir /tmp/frankenml_tabm_study \
  --python /home/lockr/projects/FrankenML_AlphaFuture2026/.venv/bin/python \
  --torch-runtime /tmp/frankenml_tabm_runtime \
  --tabm-runtime-inventory /tmp/frankenml_tabm_study/runtime_inventory.json
taskset -c 0-7 python NEW_STUDY_DIR/benchmark_regression.py run --output NEW_STUDY_DIR
python NEW_STUDY_DIR/benchmark_regression.py summarize --output NEW_STUDY_DIR
```

The [WiDS organizer's account](https://www.widsworldwide.org/get-inspired/blog/wids-datathon-impact-2022/) identifies the actual 2022 winners; this search has not recovered an executable winning solution. [Leonie's own writeup](https://www.kaggle.com/competitions/widsdatathon2022/writeups/leonie-solution-writeup) motivates prediction-based missing-feature reconstruction, but it is a 112th-place account, not SOTA. The [Imputers' author repository](https://github.com/nd265/wids-2022-datathon) reports a diverse ensemble; its notebook is not copied because earlier local review found target encoding before validation. [Official TabM](https://github.com/yandex-research/tabm/tree/28e47ae301c92ec37787dde1ce923a0793f405b4) supplies a genuinely different backend under Apache-2.0. The adapter retains the attribution and uses no numerical-embedding dependency or pretrained weights. `research.json` records these boundaries.

Transfer to the agent should follow evidence: a generic train-only missing-feature reconstruction tool with explicit columns and missing sentinels; a bounded TabM backend with honest fixed-epoch refit; and matched temporal ablations. No dataset-specific field name, sentinel, recipe or new default should enter the agent solely because this pilot was written.
