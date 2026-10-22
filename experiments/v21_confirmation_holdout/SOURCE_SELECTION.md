# Four additional V21 tasks: data preparation only

These cases were selected and approved before downloading their tables or running any model. They add row support for the existing independent-confirmation policy; they **do not replace** Glass, Vehicle, Auto MPG or Servo, and no threshold was relaxed. Airfoil and Concrete were rejected as previously used before download. The predecessor manifest lists 51 earlier local case IDs; the alias check and its hash are recorded in `data_manifest.json`. Local freshness does not establish absence from model pretraining.

| Case | Official UCI source | Source rows | Predictors | Task | Train / sealed outer |
|---|---|---:|---:|---|---:|
| Banknote Authentication | [UCI 267](https://archive.ics.uci.edu/dataset/267/banknote+authentication) | 1,372 | 4 | Macro-F1, original labels 0/1 | 1,029 / 343 |
| Waveform v1 | [UCI 107](https://archive.ics.uci.edu/dataset/107/waveform+database+generator+version+1) | 5,000 | 21 | Macro-F1, original labels 0/1/2 | 3,750 / 1,250 |
| Electrical Grid Stability | [UCI 471](https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data) | 10,000 | 12 | RMSE, original continuous `stab` | 7,500 / 2,500 |
| Naval Compressor | [UCI 316](https://archive.ics.uci.edu/dataset/316/condition+based+maintenance+of+naval+propulsion+plants) | 11,934 | 16 | RMSE, original compressor decay | 8,950 / 2,984 |

Every outer split uses one fixed seed, **20261028**, and 25% of whole exact-predictor groups. The split function receives X only, without labels or class stratification. There are no seed retries. Hash collisions would conservatively join groups. Banknote contains 1,348 distinct exact-X groups among 1,372 rows; the remaining three tables have one distinct exact-X group per row. No group crosses the outer boundary. Inner seeds 20261028/20261029 never resplit the outer data.

Waveform uses the original `waveform.data.Z` archive member, decoded with `gzip -cd`; its C generator is never executed. The alternate 40-feature member is not loaded. Grid excludes `stabf`, the categorical outcome derived from the continuous target's sign. Naval excludes the second outcome, turbine decay, from all features, groups and task inputs. Its `Features.txt` confirms 16 sensor/control variables followed by the two outcomes. Source row positions are output IDs only. All four tasks exclude the added `validation_group` from predictors.

Three of these four sources are simulations: Waveform, Grid and Naval. Their grouped random splits measure interpolation within the released simulations and do not establish performance on new physical systems or changed regimes. Exact-X grouping does not eliminate dependence between nearby simulator settings. In particular, Naval's hidden degradation grid is not used to create groups because that would require privileged target information. Banknote supplies released image descriptors, not images or a new image-processing study.

## Attribution and license evidence

- Lohweg, V. (2012), *Banknote Authentication*, [DOI 10.24432/C55P57](https://doi.org/10.24432/C55P57).
- Breiman, L. and Stone, C. (1984), *Waveform Database Generator (Version 1)*, [DOI 10.24432/C5CS3C](https://doi.org/10.24432/C5CS3C). Archive documentation attributes the construction to Breiman, Friedman, Olshen and Stone's *Classification and Regression Trees*.
- Arzamasov, V. (2018), *Electrical Grid Stability Simulated Data*, [DOI 10.24432/C5PG66](https://doi.org/10.24432/C5PG66).
- Coraddu, A., Oneto, L., Ghio, A., Savio, S., Anguita, D., and Figari, M. (2014), *Condition Based Maintenance of Naval Propulsion Plants*, [DOI 10.24432/C5K31K](https://doi.org/10.24432/C5K31K). Its archive additionally requests citation of [the original paper, DOI 10.1177/1475090214540874](https://doi.org/10.1177/1475090214540874).

The current UCI pages show CC BY 4.0. **Naval has conflicting archive evidence:** `UCI CBM Dataset/README.txt` states, “Any commercial use is prohibited.” Both notices and the README hash are retained. This preparation is local research only and does not resolve the conflict or establish permission for commercial use or redistribution. Raw archives and prepared tables remain ignored; only code, references and aggregate metadata are tracked.

## Preflight boundary

`input_preflight.json` records eight loader/split checks: four tasks × two inner seeds. `engine_preflight.json` records 16 constructors: four tasks × two seeds × LLM enabled/disabled. Both passed on exact archive SHA **17009a33a4c7cc058285bc2574e66ff8d8a7cc81d0f2efe322f2431b5f507652**, extracted in `.local_setup/v21_flat_final`. These original receipts are retained unchanged.

After the release was rebuilt, **all 16 constructors passed again** in `engine_preflight_verified.json`, using exact final archive SHA **ace719930d41cdb4729b7ea9ce6a2b42b605fc27fce083eea95525cacf3a3736**, extracted in `.local_setup/v21_flat_verified`. This second check used fresh disposable copies. Every confirmation reserve remained available, with no warnings; the counts below are the same on both packages.

| Case | Confirmation rows, seed20261028 | Confirmation rows, seed20261029 |
|---|---:|---:|
| Banknote Authentication | 203 | 211 |
| Waveform v1 | 750 | 750 |
| Grid Stability | 1,500 | 1,500 |
| Naval Compressor | 1,790 | 1,790 |

All 16 constructors had available confirmation, disjoint train/validation/confirmation groups, and identical split and initial recipe fingerprints between LLM modes. The constructor check blocks model workers, score functions, API calls and `numpy.load`; it writes only an untrained emergency prior in disposable task copies. No fitted result, API response, outer-label summary or quality score exists from this preparation. The input loader verifies original label outputs, feature counts, group exclusion and absence of sibling targets.

This preparation does not freeze a new performance comparison, reserve a runtime budget or claim an advantage. The original four V21 tasks and their unavailable-confirmation limitations remain recorded separately.
