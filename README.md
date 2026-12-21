# CBPM-FL · Federated IoT intrusion detection

[Paper](paper/CBPM-FL.pdf) · [Code](code/model.py) · [Results](results/README.md) · [Experiment report](results/Experiment%20report.pdf) · [Methods](docs/methods.md) · [Citation](CITATION.cff)

**Venkata Krishna Sai Vinay Uppuluri · Tejavathu Vishal · Jitendra Tembhurne**

How much should a server trust a client's update when some training labels are wrong and privacy noise obscures the signal?

**Class-Balanced Projected Momentum (CBPM-FL)** uses a small labeled reference sample to score each update. It moves client weights closer to equal shares when noise dominates and filters the momentum carried into the next round.

## Benchmark

![Round 20 macro F1 for CBPM-FL and nine baselines. CBPM-FL scored 99.611% on N-BaIoT and 86.033% on CICIoT2023.](docs/assets/benchmark.png)

The panels use different scales. Each dot averages IID and non-IID splits, 6 and 12 clients, three noise multipliers and 24 paired seeds. One third of the clients had approximately 60% of their training labels inverted.

CBPM-FL scored higher than FedAvg and FedProx in **48 of 48** primary comparisons. **46 of 48** passed both the paired t-test and Wilcoxon signed-rank test after Holm correction. The [extended comparisons](results/final_review/stress_tests.csv) include settings where other methods scored higher.

[Chart data](results/final_review/benchmark.csv) · [Accuracy, precision, recall and macro F1](results/final_review/classification_percent.csv) · [Statistical tests](results/final_review/tests.csv)

## Check the results in a fresh clone

Run with Python 3.11 or later. The check uses the standard library and reads only the included CSV files.

```sh
git clone https://github.com/VINAYUPPULURI/CBPM-FL.git
cd CBPM-FL
python3 tools/check_results.py
```

```text
Primary comparisons: 48/48 positive, 46/48 supported by both tests
Proposed    N-BaIoT 99.611%  CICIoT2023 86.033%
FedAvg      N-BaIoT 99.551%  CICIoT2023 84.430%
FedProx     N-BaIoT 99.551%  CICIoT2023 84.406%
```

The check recomputes the comparison counts and three headline means per dataset from aggregate tables. Recomputing p-values from individual seeds requires the original run records.

## One training round

```mermaid
flowchart TD
    A[Global model] --> B[Clients train locally with Gaussian noise]
    B --> C[Server scores progress, weaker class and history]
    R[Labeled reference sample] --> C
    C --> D[Balance classes and limit weight concentration]
    D --> E[Adjust weights for noise and aggregate updates]
    E --> F[Filter momentum and update the global model]
    F --> A
```

The server maintains a Jain weight index of at least 0.70. This measures how influence is distributed among clients. Privacy bounds apply to individual records in a single training run with fixed preprocessing and assignments. See the [protocol](code/protocol.md) for assumptions about simulated clients and test splits.

## Repository guide

| Directory | Start here |
| --- | --- |
| [code](code/) | [Aggregation and local training](code/model.py), [baselines](code/benchmark/), [analysis](code/analyze.py) |
| [docs](docs/) | [Equations and complexity](docs/methods.md), [literature review](docs/references/papers.md) |
| [paper](paper/) | [Manuscript source](paper/CBPM-FL.tex), [figures and tables](paper/figures/) |
| [results](results/README.md) | Guide to the report, metrics, ablations and statistical tests |
| [tools](tools/) | [Check aggregate results](tools/check_results.py) or [redraw the benchmark](tools/plot_benchmark.py) |

<details>
<summary>Build the paper or redraw the benchmark</summary>

Run from the repository root with pdfLaTeX installed. The IEEEtran class and manuscript figures are included.

```sh
(cd paper && for pass in 1 2 3; do pdflatex -halt-on-error CBPM-FL.tex || exit 1; done)
```

To redraw the README chart, install Matplotlib in your Python environment and run the following command from the root.

```sh
python3 tools/plot_benchmark.py
```

</details>

<details>
<summary>Requirements for the full experiments</summary>

The research scripts use Python 3.11 and [pinned dependencies](code/requirements.txt). Generating the manuscript plots requires Times New Roman. Both modes of [run.sh](code/run.sh) require additional local files and write outputs.

Processed records, detailed logs, individual seed measurements and third-party PDFs remain outside this public repository. The [methods guide](docs/methods.md) describes the original workspace and [reference checksums](docs/references/checksums.json) identify the comparison papers.

</details>
