# Full-budget v17: independent regression reasoning audit

Both original-regression runs completed and passed the pre-outer checks against unchanged archive `969dc9d68767cdb3f7f5eda2a69f431b7facfd7aaf1fce8adea7e501b0e66210`. This audit read saved inner-loop JSON only: no outer labels, predictions, comparison, or organizer score. These are previously exposed original-task development cases. `comparison_plan.json` is authoritative for four new suite runs; the legacy executor protocol has an explicitly unused `previous_offline` slot.

| Mode | Wall seconds | Successful primary fits | Inner ensemble RMSE | Full refits | Selected LLM ancestry weight |
|---|---:|---:|---:|---:|---:|
| Offline | 137.380 | 39/39 | 29.779807398 | 3/3 | 0 |
| Adaptive MiniMax | 1062.716 | 48/48 | 29.791475043 | 3/3 | 0 |

Each run had 10,620 seconds, 72 primary trials, 8 CPU threads and seed 20261025. Adaptive used real `minimax-m3.1-flash-free` via OpenCode Go, not the organizer provider. Ten calls all succeeded: one feature hypothesis, one coder and eight planner calls; five distinct LLM recipes trained. Observed output was 66,256 tokens and prompt usage 102,526; API wall time was 894.721 seconds. The 64k budget gates subsequent calls rather than limiting the server response, so the last response crossed it and there were no calls 11–12. Both queues later reported `search_exhausted`, leaving about 10,475 and 9,550 seconds respectively. There were no primary model, schema, API or refit failures.

## What the LLM actually did

| Calls | Measured action | Inner feedback and next decision |
|---|---|---|
| 1–2 | Generated `(cooling_degree_days_c - heating_degree_days_c) / (cooling_degree_days_c + heating_degree_days_c + 1)` | Parent 43.524629 → child 43.908041; call 3 explicitly rejected this direction and used the clean parent. |
| 3 | Two explicit category crosses | 43.524629 → 43.076622; actual worker metadata confirms exactly those crosses. |
| 4–5 | Same crosses on four-column entity-history branch, then paired validation | 35.144898 → 34.870774; secondary gains +0.527654 / +0.184959. |
| 6–7 | Same crosses on stronger five-column history branch, then paired validation | 33.462176 → 33.544635; secondary gains +0.527654 / −0.497420, mixed. |
| 8 | Reduce `min_child_samples` 25 → 10 on clean five-column history parent | 33.462176 → 33.813662. Low-May slice loss improved, while high-May loss worsened; later reasoning did not analyze that tradeoff. |
| 9 | Compare crossed four-column history with uncrossed five-column history | Secondary gains +0.527654 / −0.412559, mixed; all four individual fits had already been run. |
| 10 | Compare builtin residual-history t012 against t008 | Primary 31.714542 vs 33.462176; secondary gains −11.336634 / +2.474482. No later LLM call interpreted this result after token exhaustion. |

The generated code added one column, preserved original values in the saved sampled audit, trained successfully and was excluded by measured quality. There was genuine hypothesis → execution → feedback, with two small positive primary ablations and three negative ones. All five semantic recipes differed from observed builtin recipes; all five had a previously measured parent and passed structured fact citation checks. No primary semantic duplicates occurred in either mode.

The final adaptive members were `t029_3f7c477f` (0.576), `t038_85ff3af7` (0.280) and `t016_d7f9e63b` (0.144). Their complete parent chains resolve to builtin roots, and all three refits trained on 35,000 rows with zero validation rows. The inner result does not demonstrate an advantage over the complete offline run. Zero selected LLM ancestry does not exclude indirect changes through search ordering.

## Reasoning limitations

The LLM treated one-dimensional weather error slices as motivation for hypotheses, generally marking the mechanism tentative; such slices do not prove a causal interaction. Call 4's named June slice did improve (squared loss 2262.796 → 2151.362). Its named April slice was absent from the child's saved top-eight list, so its exact result cannot be established by disappearance. Call 8 correctly distinguished large squared loss from a small mean residual, but a lower leaf threshold did not improve the overall metric.

A concrete consistency error remains: call 6 defined rejection as primary non-improvement **or any** non-positive secondary fold. Call 7, after primary deterioration, changed that to rejection if **both** secondary folds deteriorated and called mixed evidence inconclusive, without explaining the revision. Continuing diagnosis is reasonable, but it is not adherence to the original falsification criterion. Call 10 subsequently did acknowledge the mixed checks rather than presenting their positive means as stable gains.

Secondary fold 0 trained on 2,117 rows in one period, with constant history features removed for the inspected recipe; fold 1 had 11,175 rows in two periods. The negative residual-history result therefore includes an early-history stress case. It must be retained and described, but does not alone identify a defective history formula or forecast failure. These adaptive folds are correlated development evidence. No later response was available to interpret the last result.

The new lag, time-gap and target-trend controls were not selected by an LLM proposal. All four research actions were `validate_recipe_pair`; there was no external research-tool invocation. The loop spent its reasoning budget before later builtin candidates established the strongest branches.

## Repeated research executions

Six of 16 secondary fits repeated prior executions; there were 10 distinct execution signatures. Equality was checked using semantic fingerprint, **complete effective configuration**, split hash, seed, thread count, time cap, task/metric/class metadata and the same frozen package. Identical scores from different history-key recipes on the one-period fold were **not** counted as duplicates.

| Repeated model/fold | Original fit | Repeated fits |
|---|---|---|
| t006, fold 0 | research_000_f0_candidate | research_002_f0_candidate |
| t006, fold 1 | research_000_f1_candidate | research_002_f1_candidate |
| t008, fold 0 | research_001_f0_baseline | research_002_f0_baseline; research_003_f0_baseline |
| t008, fold 1 | research_001_f1_baseline | research_002_f1_baseline; research_003_f1_baseline |

These repeats consumed **7.334 seconds** of measured worker execution, including **4.306 seconds** of reported model fitting; all four research actions took 20.023 seconds. Those are wall-time sums, not CPU time or guaranteed end-to-end savings. The new pair requests were different; this is failure to reuse individual research fits, separate from primary proposal deduplication. The four research-planning responses consumed 32,539 output tokens, but not all that reasoning is redundant simply because some fits can be cached.

Useful next changes are an execution-level research cache, explicit outcomes for original hypothesis rejection rules, comparable pre/post slices, support-aware temporal diagnostics, a token reserve for interpreting requested checks, and enough strong initial baselines before allocating most reasoning to early weaker branches. These are recommendations only: no frozen source or runner changes were made. Exact metrics, identities, lineage, hashes and audit limitations are in `llm_regression_review.json`.
