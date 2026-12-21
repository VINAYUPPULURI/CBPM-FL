# Results guide

[Project overview](../README.md) · [Experiment report](Experiment%20report.pdf) · [Protocol](../code/protocol.md)

The CSV files use `Proposed` for CBPM-FL, `NB` for N-BaIoT, `CIC` for CICIoT2023 and `Skew` for the non-IID allocation. The baselines are local adaptations of published methods.

## Reading the revised comparisons

- `F_NoProgress` disables the progress score, its history and the variance gate together. The measured gap reflects all three changes.
- The shared LSHFed implementation splits the remaining weight equally among clients tied at the distance cutoff. The historical comparison keeps its original implementation.
- Constant paired differences leave the paired t-test, confidence bounds and standardized effect blank. Those comparisons remain in the Holm family and cannot pass the joint test.

## Main experiment · 20 rounds

| Question | File |
| --- | --- |
| How do the nine baselines and additional controls compare? | [Mean macro F1 by dataset](final_review/benchmark.csv) |
| How do IID and non-IID partitions differ? | [Classification metrics](final_review/classification_percent.csv) |
| What are the pooled metrics? | [Overall results](final_review/overall_percent.csv) |
| Which differences passed both statistical tests? | [Paired comparisons and ablations](final_review/tests.csv) |
| How do noise and round count change the privacy bound? | [Privacy accounting](final_review/privacy.csv) |
| Which coefficients were selected on development data? | [Frozen parameters](locked.json) |

In `tests.csv`, filter to `family=primary` for the 48 comparisons with FedAvg and FedProx. A positive `delta` favors the left method. The `both_holm` field uses the two adjusted p-values within that family. The [summary check](../tools/check_results.py) reads these rows.

## Extended experiment · 40 rounds

The extended study used a separate test panel, 6 or 24 clients and noise multiplier 4. Avoid comparing the two panels as if only the round count changed.

| Question | File |
| --- | --- |
| What happens as label corruption increases? | [Summary by corruption rate](final_review/stress_summary.csv) |
| Does adaptive weighting help with momentum held constant? | [Equal-weight comparison](final_review/weighting.csv) |
| Which differences are supported at rounds 20 and 40? | [Individual conditions](final_review/stress_tests.csv) |
| What changes with client count? | [Exploratory scale comparisons](final_review/scale.csv) |

Classification scores in the main benchmark are percentages. The extended summary stores scores as fractions. Paired F1 differences are in percentage points.

## Historical comparison · 10 rounds

[Matched results](final_review/table_vi.csv) and [paired tests](final_review/table_vi_tests.csv) use earlier client assignments. See [the methods guide](../docs/methods.md) for differences in detectors, training data and privacy settings.
