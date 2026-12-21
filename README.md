# CBPM-FL · Federated IoT intrusion detection

[Paper](paper/CBPM-FL.pdf) · [Code](code/model.py) · [Results](results/README.md) · [Experiment report](results/Experiment%20report.pdf) · [Methods](docs/methods.md) · [Citation](CITATION.cff)

**Venkata Krishna Sai Vinay Uppuluri · Tejavathu Vishal · Jitendra Tembhurne · Syeda Zeenat Marshoodulla**

**CBPM-FL trains a shared detector to classify IoT network traffic as benign or malicious.** The project studies how a server can combine updates from multiple clients when some training labels are wrong and noise added for privacy makes update quality harder to judge.

In the main experiment, CBPM-FL reached **86.03% macro F1 on CICIoT2023**, compared with **84.43% for FedAvg**. The improvement was smaller on N-BaIoT, where both methods already exceeded 99.5%.

[How it works](#how-it-works) · [Experiments](#experiments) · [Results](#results) · [Check the results](#check-the-results-in-a-fresh-clone) · [Repository guide](#repository-guide)

## Why client weights matter

Imagine six IoT networks training a detector together. Each network keeps its traffic records locally and sends the server a model update. Two networks have accidentally labeled many attacks as benign and vice versa.

With equal amounts of training data, **FedAvg** gives every client one sixth of the influence. The two affected clients therefore control one third of the update. Discarding them entirely could also lose useful information.

**Class-Balanced Projected Momentum (CBPM-FL)** adjusts each client's influence every round. The server has a separate, trusted sample of 512 benign and 512 attack records. It uses that sample to judge whether an update is likely to help, without knowing which clients have incorrect labels.

## How it works

```mermaid
flowchart LR
    A["Global model"] --> B["Local training<br/>with Gaussian noise"]
    B --> C["Score each<br/>client update"]
    R["Labeled reference<br/>sample"] --> C
    C --> D["Adjust weights<br/>and combine"]
    D --> E["Filter momentum<br/>and update model"]
    E --> A
```

### 1. Train locally

Each simulated client starts with the same logistic regression detector and takes two local training steps. The client adds Gaussian noise to each mean gradient before sending the resulting model update to the server.

### 2. Score each update

The server compares the direction of each update with the direction that would reduce errors on the reference sample.

| Signal | What the server asks |
| --- | --- |
| Overall progress | Does the update help the detector across both classes? |
| Weaker-class progress | Does it help the class with the higher current loss? |
| History | Has this client consistently contributed useful updates in earlier rounds? |

For example, if attacks are harder to detect than benign traffic, an update that improves attack detection receives extra credit. That bonus shrinks as the two class losses converge.

### 3. Choose weights and update the model

The server rewards useful updates while penalizing a combined update that favors one class too strongly. It keeps **Jain’s fairness index at or above 0.70** to limit how much influence a few clients can accumulate. When privacy noise could explain the observed score differences, the weights move closer to equal shares.

**Projected momentum** controls what the model remembers. The server keeps the part of past momentum aligned with the two class gradients and reduces the remaining component when its estimated noise is high. It then combines that history with the current weighted update.

See [the equations and computational cost](docs/methods.md) or follow `refstats()`, `plane()` and `assigned()` in [model.py](code/model.py).

## Experiments

Both studies use **N-BaIoT** and **CICIoT2023**. The IID split assigns records randomly. In the non-IID split, attacks account for 25% of the records at half the clients and 75% at the others, before label inversion.

| Setting | Main benchmark | Extended study |
| --- | --- | --- |
| Clients | 6 or 12 | 6 or 24 |
| Communication rounds | 20 | 40 |
| Gaussian noise multiplier | 2, 4 or 8 | 4 |
| Labels inverted at affected clients | 60% | 0%, 20%, 40% or 60% |
| Affected share of clients | One third | One third |
| Paired seeds | 24 | 24 fresh seeds |
| Test records per dataset | 4,096 | 2,048 on a separate panel |

The benchmark uses a common detector and matched data splits for nine literature-based adaptations. CBPM-FL also requires labeled server data, which FedAvg and FedProx do not use. The [protocol](code/protocol.md) describes the split checks and the [literature review](docs/references/papers.md) explains the baseline choices.

## Results

**Macro F1** gives equal importance to benign traffic and attacks by averaging their individual F1 scores. Each dot below shows a round-20 mean across client counts, data splits, noise levels and seeds. The two panels use different scales.

![Round 20 macro F1 for CBPM-FL and nine baselines. CBPM-FL scored 99.612% on N-BaIoT and 86.026% on CICIoT2023.](docs/assets/benchmark.png)

| Dataset | CBPM-FL | FedAvg | FedProx | Gain over FedAvg |
| --- | ---: | ---: | ---: | ---: |
| CICIoT2023 | **86.026%** | 84.428% | 84.410% | +1.599 points |
| N-BaIoT | **99.612%** | 99.552% | 99.551% | +0.060 points |

**How consistent was the improvement?** CBPM-FL had higher mean macro F1 in all 48 primary comparisons against FedAvg and FedProx. In 46, both the paired t-test and Wilcoxon signed-rank test supported the improvement after Holm correction. The [extended comparisons](results/final_review/stress_tests.csv) include settings where other methods scored higher.

**How much did weighting contribute?** In the extended study, the researchers kept the momentum rule fixed and switched to equal weights. Mean macro F1 fell from 90.488% to 90.338%. The [paired estimate](results/final_review/weighting.csv) was **+0.150 percentage points** for adaptive weighting, with a 95% confidence interval of +0.128 to +0.172 points. Adaptive weighting led in 17 of 32 settings, with 10 significant gains and two significant losses. The two studies use different test panels, so their scores cannot isolate the effect of training longer.

[Chart data](results/final_review/benchmark.csv) · [Accuracy, precision, recall and macro F1](results/final_review/classification_percent.csv) · [Statistical tests](results/final_review/tests.csv)

### What the evaluation covers

- **Privacy.** The [privacy calculations](results/final_review/privacy.csv) bound the influence of one record in a single training run under fixed preprocessing and client assignments. They exclude tuning and repeated releases.
- **Fairness.** Jain’s index measures how evenly clients share influence. Individual devices can still have different detection rates.
- **Generalization.** The experiments simulate clients on fixed test samples. The paired tests measure variation across training seeds. Related CICIoT2023 flows may still span partitions, and performance on new live networks remains unknown.

## Check the results in a fresh clone

Run with Python 3.11 or later. The check uses the standard library and reads only the included CSV files.

```sh
git clone https://github.com/VINAYUPPULURI/CBPM-FL.git
cd CBPM-FL
python3 tools/check_results.py
```

```text
Primary comparisons: 48/48 positive, 46/48 supported by both tests
Proposed    N-BaIoT 99.612%  CICIoT2023 86.026%
FedAvg      N-BaIoT 99.552%  CICIoT2023 84.428%
FedProx     N-BaIoT 99.551%  CICIoT2023 84.410%
```

The check recomputes the comparison counts and three headline means per dataset from aggregate tables. Recomputing p-values from individual seeds requires the original run records.

With NumPy, pandas and SciPy installed, run `python3 code/test_updates.py` for six [regression tests](code/test_updates.py) covering allocation, corruption rates, method names, statistical edge cases, the progress ablation and LSHFed tie handling.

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

The research scripts use Python 3.11 and [pinned dependencies](code/requirements.txt). The plot generator prefers Times New Roman and supports serif fallbacks. It writes to `results/figures/` to preserve the manuscript copies in `paper/figures/`. Both modes of [run.sh](code/run.sh) require additional local files and write outputs.

Processed records, detailed logs, individual seed measurements and third-party PDFs remain outside this public repository. The [methods guide](docs/methods.md) describes the original workspace and [reference checksums](docs/references/checksums.json) identify the comparison papers.

</details>
