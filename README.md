# CBPM-FL for IoT Intrusion Detection Under Label Corruption

[Manuscript](paper/CBPM-FL.pdf) · [LaTeX](paper/CBPM-FL.tex) · [Experiment report](results/Experiment%20report.pdf) · [Implementation](code/model.py) · [Protocol](code/protocol.md)

**Venkata Krishna Sai Vinay Uppuluri, Tejavathu Vishal and Jitendra Tembhurne**

How much influence should a client have when some training labels are wrong and privacy noise obscures the quality of its update?

Class-Balanced Projected Momentum (CBPM-FL) scores each update using overall progress, progress on the weaker class and historical performance. The server uses a labeled reference sample to compute these scores. It moves weights toward equal shares when noise dominates, enforces a minimum Jain weight index of 0.70 and filters accumulated momentum.

## Results at round 20

Mean macro F1 (%) over IID and non-IID partitions, 6 and 12 clients, Gaussian noise multipliers of 2, 4 and 8, and 24 paired seeds. One third of clients had approximately 60% of their training labels inverted.

| Method | N-BaIoT | CICIoT2023 |
| --- | ---: | ---: |
| FedAvg | 99.551 | 84.430 |
| FedProx | 99.551 | 84.406 |
| FedDyn | 99.606 | 85.803 |
| **CBPM-FL** | **99.611** | **86.033** |

CBPM-FL had higher mean macro F1 in all 48 primary comparisons against FedAvg and FedProx. Both the paired t-test and Wilcoxon signed-rank test supported 46 of those differences after Holm correction. The [extended study](results/final_review/stress_tests.csv) includes settings where other methods performed better.

- [Nine baseline adaptations](results/final_review/benchmark.csv) and [accuracy, precision, recall and macro F1 by partition](results/final_review/classification_percent.csv)
- [Paired tests and ablations](results/final_review/tests.csv) and [equal-weight control](results/final_review/weighting.csv)
- [Privacy accounting](results/final_review/privacy.csv) and [methods and complexity](docs/methods.md)
- [Literature review](Literature%20Survey%20Reference%20Papers/papers.md) and [selected coefficients](results/locked.json)

The CSV files use `Proposed` for CBPM-FL and `Skew` for the non-IID split. Comparisons use local adaptations of published methods. The reported privacy bounds apply to individual records in a single training run under fixed preprocessing and partition assumptions. Jain's index measures the distribution of client weights. The experiments use simulated clients and fixed test samples.

## Build the manuscript

With pdfLaTeX installed, run these commands from the repository root. The figures and IEEEtran class are included.

```sh
cd paper
pdflatex CBPM-FL.tex
pdflatex CBPM-FL.tex
pdflatex CBPM-FL.tex
```

## Experiment environment

The [training scripts](code/) use Python 3.11 and [pinned dependencies](code/requirements.txt). Regenerating the paper plots also requires Times New Roman.

This private repository contains the manuscript, code and aggregate results. The processed records, detailed run logs, per-seed measurements and third-party PDFs remain in the research workspace. The manuscript builds independently. Both modes of `code/run.sh` require additional local files and write outputs, so use a working copy of the complete workspace for reproduction. See the [protocol](code/protocol.md) for split construction and evaluation limitations.
