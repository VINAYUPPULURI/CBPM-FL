# Methods and local reproduction notes

All paths below are relative to the repository root. Some commands require files retained in the original research workspace.

## Adaptive update

For binary logistic regression, transform features with signed log1p and standardize using the trusted sample alone. Apply tanh to half the standardized value, append reference-centered absolute activations and a bias, then normalize each vector to unit length. This gives 231 parameters for N-BaIoT and 79 for CICIoT2023. The server uses 512 labeled reference rows per class. Availability of these trusted labels matters when comparing with FedAvg.

Each round, client i sends the difference d_i between its locally trained parameters and the broadcast parameters. On the reference sample compute class losses L_0, L_1 and negative gradients g_0, g_1 at the broadcast model. Let unit denote L2 normalization with a denominator floor of 1e-12. Compute three quality indicators.

1. Progress a_i = d_i · unit(g_0 + g_1).
2. Weak-class progress r_i = d_i · unit(g_worst) times |L_1 − L_0| / (L_1 + L_0). The higher-loss class is worst.
3. History h_i is the previous moving average. After scoring, set h_i ← 0.7 h_i + 0.3 a_i. Initialize at zero.

With n records per client, noise multiplier b and two steps of size 1.5, use nominal projected noise τ = 1.5 √2 (2b/n). Divide a + r + Hh by the largest of its population standard deviation, τ and 1e−8 to get s. Divide d_i · unit(g_1 − g_0) by the largest of its across-client RMS, τ and 1e−8 to get x_i. The class penalty discourages net movement toward just one class.

Maximize p·s + entropy(p) − λ(p·x)²/2 on the probability simplex. Stationarity gives p = softmax(s − u x), where u = λ p·x. The residual has derivative 1 + λ Var_p(x) and its root lies between λ min(x) and λ max(x). Use 16 bisections. With K clients, uniform vector U and sample variance V of a, use

    w = U + (p − U) min(1, sqrt((1/0.70 − 1)/(K ||p−U||²))) max(0, 1 − τ²/V)

Use denominator floors of 1e−20. This gives Jain index 1/(K ||w||²) at least 0.70 since U is orthogonal to p−U. It measures current weight concentration. It says nothing directly about per-device error parity.

Let P project onto the span of the two gradients using singular values above 1e−7. For previous momentum m, parameter count D, rank q and scalar variance estimate v, set

    o = (I − P)m
    c = max(0, 1 − (D − q)v / max(||o||², 1e−20))
    m ← Σ w_i d_i + μ(Pm + c o)
    θ ← θ + m
    v ← τ² ||w||² + (μc)² v

Initialize m and v at zero. The variance recursion and noise gate are heuristics because weights depend on the noisy updates. The joint validation grid covers H in {0.5,1}, λ in {1,4} and μ in {0.9,0.95}. The 0.70 floor and 0.7 history decay are design choices. The ablations assess sensitivity and cannot prove optimality.

## Privacy scope

Assume a fixed partition, preprocessing, corruption mask and public reference sample. Replacing one already allocated training record changes a mean logistic gradient by at most 2/n in ideal arithmetic because |sigmoid − label| ≤ 1 and inputs have unit norm. Both local full-batch steps add independent Gaussian noise with coordinate standard deviation 2b/n before upload. The server sees each noisy update. Scores, weights and momentum use only these updates, the public reference and previous state.

Under [Gaussian zCDP and composition](https://arxiv.org/abs/1605.02065), each step costs 1/(2b²). Disjoint clients compose in parallel. Across T rounds ρ = T/b² and ε = ρ + 2√(ρ log(1/δ)) at δ = 10⁻⁶. No subsampling amplification is assumed. This is a conditional record-level calculation for a single training transcript. It excludes upstream selection, tuning, diagnostics, evaluation outputs, repeated training and publication of raw data or local logs. It does not protect an entire device. NumPy simulation uses finite precision and fresh pseudorandom draws. Production deployment needs a vetted private implementation. Membership AUC ranks original-label margins, equivalent to negative logistic loss, with half credit for ties. Fixed member and nonmember panels can differ systematically.

## Per-round complexity

Let N denote total training records, E local steps, K clients, D parameters and R trusted records. All federated methods spend O(END) on local gradients. FedProx and FedDyn add O(EKD) local arithmetic. Costs below exclude buffered updates, dataset storage and common model state.

| Method | Server work | Extra state or working memory |
|---|---|---|
| FedAvg, FedProx | O(KD) | O(D) |
| FedAvgM, FedHybrid adaptation | O(KD) | O(D+K) with streamed distances |
| FedDyn | O(KD) | O(KD) including dual state |
| FLTrust | O(ERD+KD) | O(D+K) plus reference batch |
| Zeno | O(KRD+K log K) | O(KR+KD) vectorized |
| FedVal | O((K+5)RD+KD) | O(KR+KD) vectorized |
| LSHFed | O(16KD+K log K) | O(16D+16K) |
| Proposed | O(RD+KD+16K) | O(D+K) persistent plus O(RD) reference batch |

The two-row SVD takes O(D). Dense NumPy temporaries can add O(KD) memory including normalized or centered updates. A float32 broadcast and upload cost 8D bytes per client per round before headers under unicast. At T rounds multiply work and traffic by T. The trusted-only controls have no uploads.

## Extended evaluation

Pages 6–8 of the experiment report describe the stricter panel. The second panel is an internal stress test with the same held-out groups. Related flows could survive because the CICIoT2023 shard lacks session and device identifiers. Excluding near neighbors alters the population. Neither the first nor second panel estimates deployment prevalence. The corrected split procedure in prepare.py rejects near matches to the development pool and original test before any predictions on the strict panel. Exact transformed features and sampled record IDs are checked across roles. No claim of zero leakage follows from these tests.

The same frozen weights and training procedure are used in both experimental designs. In extend.py, rate is a percentage among affected clients. In the original run.py, flip is a binary scenario flag and 1 means 60 percent. For the extension, the same client IDs and a nested prefix of the same local permutation determine corruption for each seed. The 24-client tests use 512 records per client. Only b=4 is evaluated at 40 rounds. No model is selected on these scores.

- results/extension.csv.gz stores all 168,960 additional round records. stress_metrics.csv and stress_summary.csv in results/final_review use fractions. The latter averages round 40 over both client counts and allocations.
- weighting.csv summarizes the primary extended comparison in percentage points. Average the 32 settings first within each seed, then pair the resulting 24 values. The uniform control keeps the same filter and changes the weights, which also changes the noise variance estimate. Noise draws are independent. stress_tests.csv includes 288 secondary tests per test type. scale.csv contains eight exploratory pooled contrasts with a separate Holm correction. These contrasts were added after the extension ran.
- paper/figures contains three vector PDF figures and five LaTeX tables. Use a full-width figure for the two-panel plots. Each table is a complete table* environment. The corruption and weighting figures show pointwise t intervals on 24 seed averages. The duration figure averages rates and allocations.
- The largest gain over uniform on CICIoT2023 occurred at 60 percent corruption. The history ablation alone lacked clear evidence of benefit. Interpret these observations alongside all conditions.

## Gaussian privacy calculation

Following [Dong, Roth and Su, Gaussian Differential Privacy, Corollary 2.13 and Section 3](https://arxiv.org/pdf/1905.02383), each Gaussian step with noise b times sensitivity satisfies μ = 1/b Gaussian DP. Conditional composition for two steps per round gives μ = √(2T)/b. For a fixed assignment, only one client changes under record replacement. The entire adaptive training transcript is bounded by composing the steps of that client, with other updates and the server treated as conditional processing. The calculation accounts for all rounds, even though only the local final deltas are transmitted.

Solve δ = Φ(μ/2 − ε/μ) − exp(ε) Φ(−μ/2 − ε/μ) by bracketed root finding in code/evidence.py. privacy.csv contains the original zCDP conversion in epsilon at δ = 10⁻⁶ and tighter Gaussian conversions in GDP_eps_1e6 and GDP_eps_1e8 at δ = 10⁻⁶ and 10⁻⁸. The calculation checks the numerical residual and monotonicity. Noise scales per coordinate grow with client count, so the privacy bound stays constant for a given b and T. The two privacy calculations bound the same ideal mechanism. A tighter calculation does not change measured performance.

Repeating a mechanism on overlapping records costs additional privacy. With fixed preprocessing and fixed record assignments in each run, a conservative ideal joint bound uses μ² = Σ 2T_j / b_j² over all training runs involving that record. For example 24 repeats of the 40-round b=4 design alone give μ² = 120. A record moving between roles, private tuning, raw local logs, confusion counts, membership diagnostics and data-dependent splitting are outside this calculation. The full research folder is not a DP release. The main study's membership test is diagnostic only and the extension does not repeat it.

## Matched AQA-FL Table VI experiment

AQA-FL is an unpublished earlier version of CBPM-FL. Its saved results provide the historical comparison.

See pages 9 and 10. Use paper/figures/table_vi.tex for the historical comparison and paper/figures/table_vi_private.tex for the matched private detector. Include citations from the original Table VI for the historical methods and identify the earlier study as the source of its baseline data. Table numbering is automatic. These panels differ from the current project's larger training sets on pages 1–8.

The fixed comparison panels in data/final/TableVI.npz contain all 96 assignments with training, test and reference data, labels and assignment digests. Repeated feature rows are stored once per dataset. The normal rerun recomputes all 2,112 shared evaluations and uses the 432 saved historical rows in results/comparison/selected_runs.csv. Use python code/table_comparison.py --run for the shared comparison alone and then bash code/run.sh verify.

To check historical baselines against the saved confusion counts, run python code/replay_baselines.py --sample for 18 runs or omit --sample for all 432. To rebuild the historical CSV in a working copy, run python code/replay_baselines.py --replace before bash code/run.sh rerun. This requires PyTorch and scikit-learn. Versions and hardware may affect replay.

The original data selection, deduplication and preprocessing require the raw sources named in results/final_splits.json. Only after restoring those files, run python code/prepare.py and python code/table_comparison.py --prepare to rebuild the processed inputs. These optional commands are separate from normal training. For sharing the project, include data/final in its original location.

The two arms are original splits (offline) and original stricter holdouts (holdout). For each, pair seeds 1101–1112 within each dataset and assignment. Each test contains 1,024 attacks and 1,024 benign records. The old allocator selects 3,072 training rows, 512 per client, with 307 label inversions at two clients. Before new training, check every training ID digest and repeat the original FedAvg model to match every confusion count across 96 assignments. The remaining historical rows reuse measured runs from the parent project. R15 is FL-CNN and R16 is the small MLP. These two and R13 were included only on the original splits in the historical table.

The new model keeps its locked coefficients, two local gradient steps and bounded feature map on the original reference-standardized features. The trusted reference contains 512 N-BaIoT or 1,024 CICIoT2023 records. The historical architectures use different optimizers and the proposed method uses labeled reference information. The comparison cannot isolate aggregation alone. Prior exploratory runs may have used overlapping records. Treat this as an internal benchmark.

The Shared offline and Shared private panels run all nine paper adaptations plus uniform and proposed on the same bounded model. Noise is disabled for b=0, while b=4 uses the standard single-transcript bound for 10 rounds. The original nonprivate baseline runs have no DP guarantee. No cross-panel significance claims are made. results/final_review/table_vi.csv gives means and table_vi_tests.csv gives 245 paired contrasts. The four-cell average pairs seed means before testing. Holm applies by panel and separately across all 245 tests as a sensitivity check, separately by test type. The both field uses within-panel correction. Confidence intervals are pointwise.
