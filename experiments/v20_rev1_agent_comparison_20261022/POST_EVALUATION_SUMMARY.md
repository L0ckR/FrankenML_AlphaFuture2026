V20 rev1: summary of sealed saved results.

32 completed attempts; metrics copied from the finished comparison without rescoring.

| Case | Metric | Seed | Offline | Live LLM | Utility gain | Outcome |
|---|---|---:|---:|---:|---:|---|
| iranian_churn | macro_f1 | 20261026 | 0.93714973 | 0.93911079 | 0.0019610675 | better |
| iranian_churn | macro_f1 | 20261027 | 0.93863556 | 0.93863556 | 0 | tie |
| parkinsons_motor | rmse | 20261026 | 5.2564737 | 5.2564737 | -0 | tie |
| parkinsons_motor | rmse | 20261027 | 6.2785603 | 6.2859628 | -0.0074024915 | worse |
| farm_ads_text | macro_f1 | 20261026 | 0.8966249 | 0.89783804 | 0.0012131394 | better |
| farm_ads_text | macro_f1 | 20261027 | 0.90897332 | 0.9091468 | 0.00017348223 | better |
| yeast_cluster | silhouette | 20261026 | 0.19572999 | 0.20221848 | 0.0064884969 | better |
| yeast_cluster | silhouette | 20261027 | 0.18278749 | 0.19790178 (failed) | — | unavailable_or_failed |
| shill_bidding_anomaly | roc_auc | 20261026 | 0.96892776 | 0.96784979 | -0.0010779668 | worse |
| shill_bidding_anomaly | roc_auc | 20261027 | 0.9682487 | 0.96638205 | -0.0018666488 | worse |
| sushi_preferences_rank | ndcg_at_10 | 20261026 | 0.71414776 | 0.71414776 (failed) | — | unavailable_or_failed |
| sushi_preferences_rank | ndcg_at_10 | 20261027 | 0.70866182 | 0.70866182 | 0 | tie |
| power_plant | rmse | 20261026 | 2.9562307 | 2.9518075 | 0.0044232437 | better |
| power_plant | rmse | 20261027 | 2.9423312 | 2.9398763 | 0.0024548656 | better |

Positive utility gain is better in the task’s own metric direction. Failed values, when retained, do not count as wins.

| Previous-release control | Metric | Previous offline | Current offline | Utility gain | Outcome |
|---|---|---:|---:|---:|---|
| iranian_churn | macro_f1 | 0.93172307 | 0.93714973 | 0.0054266509 | better |
| parkinsons_motor | rmse | 5.2564737 | 5.2564737 | -0 | tie |
| farm_ads_text | macro_f1 | 0.88621665 | 0.8966249 | 0.010408254 | better |
| power_plant | rmse | 2.9373364 | 2.9562307 | -0.018894307 | worse |

Pair outcome counts, without averaging metric scales:

- supervised_regression_classification: better=5, tie=2, worse=1
- unsupervised_clustering_anomaly: better=1, unavailable_or_failed=1, worse=2
- ranking: tie=1, unavailable_or_failed=1

| Mode | Valid/attempted | Summed wall s | Primary fits | Secondary fits | Refit attempts | API attempts/valid responses |
|---|---:|---:|---:|---:|---:|---:|
| offline | 14/14 | 1333.657 | 626 | 0 | 21 | 0/0 |
| adaptive | 12/14 | 9676.373 | 656 | 48 | 24 | 111/92 |
| previous_offline | 4/4 | 517.351 | 288 | 0 | 5 | 0/0 |

| Live case | Seed | Selected LLM ancestry weight | Selected current-code weight | Internal final guard |
|---|---:|---:|---:|---|
| iranian_churn | 20261026 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| iranian_churn | 20261027 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| parkinsons_motor | 20261026 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| parkinsons_motor | 20261027 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| farm_ads_text | 20261026 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| farm_ads_text | 20261027 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| yeast_cluster | 20261026 | 1 | 0 | unavailable |
| yeast_cluster | 20261027 | 1 | 1 | unavailable |
| shill_bidding_anomaly | 20261026 | 0.25 | 0.25 | fixed_bounded_label_free_exploration; structural selection rule, no confirmation decision |
| shill_bidding_anomaly | 20261027 | 0.25 | 0.25 | fixed_bounded_label_free_exploration; structural selection rule, no confirmation decision |
| sushi_preferences_rank | 20261026 | 0 | 0 | single_reserved_query_confirmation: accepted=False; Improvement is smaller than the paired query uncertainty margin |
| sushi_preferences_rank | 20261027 | 0 | 0 | single_reserved_query_confirmation: accepted=False; Improvement is smaller than the paired query uncertainty margin |
| power_plant | 20261026 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |
| power_plant | 20261027 | 0 | 0 | single_reserved_supervised_confirmation: accepted=False; no_eligible_primary_improvement |

Technical/evaluation failures: 2/32.

- 20261027/adaptive/yeast_cluster: returncode=1; evaluation_error=False; codes=
- 20261026/adaptive/sushi_preferences_rank: returncode=1; evaluation_error=False; codes=

The JSON contains exact guard receipts, per-run resources, unresolved ancestry, source hashes and refit status.

- Reads saved metrics only: no predictions, labels, model loading or rescoring.
- LLM/code ancestry and selected weights are structural provenance, not causal contribution.
- Confirmation is internal training evidence from report.selection.selection_guard; it is not the outer result.
- Two seeds share one outer partition. Counts across tasks do not establish statistical significance.
- No raw metric average across cases or task types. Failed/unavailable pairs never count as wins.
- Resource totals are sums of per-run wall durations, not elapsed study time; missing values remain explicit.
- Previous-release controls use a different engine and inner-validation policy; their gains are separate.
