# What the 24 supplied papers contribute

The table records all 24 screened papers. The checksum manifest identifies 13 reference PDFs kept separately. The benchmark tests nine paper-based aggregation or optimization rules on one common binary detector. All private runs use the same two-step Gaussian training mechanism. Results refer to the local adaptations, not to published performance or a reproduction of the original hardware, architectures or tasks.

| Paper | Decision and interpretation |
|---|---|
| R01 | Personalized local aggregation for vehicle recommendation requires recommendation data and personalization objectives. Excluded. |
| R02 | Cluster-specific privacy budgets and model shuffling require a different threat model. Kept as related work. |
| R04 | Label encryption and industrial model protection address access control. No independent aggregation baseline. |
| R06 | IoT-CAD data and forensic task paper. Outside the two selected sources. |
| R07 | **FedAvgM**, section 4.2, momentum 0.9 chosen here. Replaces the paper's anomaly detector with the shared classifier. |
| R08 | **FedDyn**, algorithm 1, full participation and dynamic linear correction, alpha 0.05. Two noisy local steps approximate the subproblem. |
| R12 | Adversarial threat study. No attack implementation or resilience claim. |
| R13 | **LSHFed** adaptation. The shared detector uses 16 fixed random hyperplanes. Rank the Hamming distances from the previous aggregate, using the mean update in round one. Keep half the client mass and divide boundary ties equally. The historical panel retains its original ring selection. No distributed election is simulated. |
| R14 | FedForensics-IoT combines a CNN autoencoder with feature-distribution weighting. Requires nonpublic feature statistics outside the budget. |
| R15 | CNN architecture study. The common-backbone comparison isolates aggregation. |
| R16 | Blockchain MLP study. Ledger and network architecture differ. |
| R17 | FedCAD uses FedAvg, already included. Multi-attribute attribution requires different labels. |
| R18 | Survey and IoT-LF framework. Background only. |
| R19 | Causal explanations require an explanatory representation outside this experiment. |
| R20 | **FedAvg**, sample-weighted averaging. Equal sample sizes give equal weights. |
| R21 | **FedProx** with proximal coefficient 0.05 and FedAvg aggregation. |
| R22 | **FedVal** class-only variant of equations 2–5. Balanced reference, classwise absolute deviation, C=3. The shared slope cancels on normalization. Exponent search starts at 3, tries offsets 0, ±0.5 and ±5, bounded to [0,20]. |
| R23 | **FLTrust** with two clean reference steps, positive cosine and reference-norm scaling. Zero total trust means no update. |
| R24 | **Zeno** synchronous adaptation. Rank the reference loss after each delta plus 0.001 times its squared norm and average the best two thirds. |
| R26 | FedRG requires feature clustering, sample relabeling and a learned noise model. Excluded from this common-backbone comparison. |
| R27 | **FedHybrid** adaptation. Reduce step size by one plus the noisy gradient norm. Weight by exponential negative distance to the mean. Use the common client Gaussian mechanism in place of aggregate Laplace noise. |
| R28 | Confidence calibration background. |
| R29 | Gradient clipping and Gaussian noise background. No subsampling amplification is used here. |
| R31 | Jain's index for client weights. |

## Limits on novelty

Class-specific validation (R22), trusted directions (R23) and loss-based screening (R24) precede this work. [Malekmohammadi et al., ICML 2024](https://proceedings.mlr.press/v235/malekmohammadi24a.html) also study noise-aware weighting. [FedSPA](https://www.comp.hkbu.edu.hk/~henrydai/pubs/FedSPA-KDD2026.pdf) studies subspace filtering. The proposed combination couples a class-imbalance penalty in the weights to a noise gate, an explicit influence constraint and selective filtering of stored momentum. Its novelty requires broader review. The individual components are not claimed as discoveries.

## Focused prior-art review for the extended experiment

Searches covered noisy-label aggregation, privacy-aware weights, history and trust, class imbalance, gradient alignment and projected momentum. This is a targeted review of accessible papers and abstracts. These additional studies were screened for overlap only. No published accuracy comparison is inferred from this review.

| Prior work | Overlap and distinction |
|---|---|
| [Malekmohammadi et al., ICML 2024](https://proceedings.mlr.press/v235/malekmohammadi24a.html) | Noise-aware aggregation for heterogeneous privacy requirements predates this design. Here the multiplier is shared within a run and a variance estimate controls shrinkage toward equal weights. |
| [DP2Guard, 2025 preprint](https://arxiv.org/abs/2507.16134) | Historical trust and SVD-based gradient features are precedents. Here the SVD uses two trusted class gradients and controls retention of old momentum. |
| [FedDNL](https://doi.org/10.1016/j.knosys.2025.115085) | Differentiated treatment of noisy clients and noise-aware weighting already exist. The current rule uses projected progress, without estimating a client label-noise rate. |
| [FedSPA, KDD 2026](https://www.comp.hkbu.edu.hk/~henrydai/pubs/FedSPA-KDD2026.pdf) | Subspace filtering for private federated learning is established. The proposed filter preserves the current weighted update and shrinks the component of stored velocity orthogonal to the two class gradients. |
| [Fed-LAA, 2026](https://doi.org/10.1016/j.asoc.2026.115676) | Gradient alignment determines layer-specific weights. This detector has one weight per client with an explicit penalty on mean class-direction movement. |
| [Entropy-weighted aggregation, 2026](https://www.sciencedirect.com/science/article/pii/S0925231226017960) | Using local label entropy and inverse loss differs from maximizing the entropy of server weights subject to a soft directional balance penalty. |

The most defensible contribution is the specific coupling of a scalar class-direction penalty, a noise-dependent mixture with a Jain floor and a projected momentum update. I found no exact match among the screened designs. This search cannot establish priority. The uniform ablation isolates the weighting policy as a whole, including its effect on the variance recursion. Individual indicator ablations are needed for claims about each term.
