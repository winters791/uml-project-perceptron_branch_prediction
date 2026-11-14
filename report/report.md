---
title: "Perceptron Branch Prediction on CBP2025 Traces: Comparison with Classic and Offline Machine-Learning Predictors"
subtitle: "UML501 Machine Learning — Thapar University"
---

# 1. Introduction

A processor keeps many instructions in flight at once. When it meets a conditional branch (an `if` or a loop test) it does not yet know which instruction comes next, so it guesses. A wrong guess discards the work done on the wrong path and costs roughly 15–20 cycles. Predicting a branch is therefore a **binary classification** problem: the label is *taken* or *not taken*, and the features are the branch address and the history of recent outcomes. Unlike most classification tasks the prediction must be made in a fraction of a clock cycle, with a few kilobytes of memory, learning online from each outcome.

The classic hardware predictor is a table of 2-bit saturating counters. Jiménez and Lin (2001) proposed instead giving every branch a **perceptron** that takes the global history as ±1 inputs. This project implements that predictor from scratch and compares it with the classic ones on real program traces, with offline scikit-learn models on the hardest branches, shows where linear models fail, clusters branches by behaviour and fits a regression of misprediction against hardware budget.

# 2. Background

**2-bit counter (bimodal).** A table of N counters (0–3) indexed by `(pc >> 2) mod N`; predict taken if the counter is ≥ 2; move it up on taken and down on not-taken (Smith, 1981).

**gshare.** The same counters indexed by `(pc >> 2) XOR history`, where the history register holds the last log2 N global outcomes (McFarling, 1993). It lets a branch use different counters depending on recent history.

**Perceptron.** Each row of a weight table `W` (N rows, h+1 weights of 8 bits) is a perceptron. With inputs x₁…x_h ∈ {−1, +1} (+1 = taken) and a bias input x₀ = 1, the output is y = Σ wⱼxⱼ; the prediction is taken if y ≥ 0. The row is trained when the prediction was wrong or |y| ≤ θ, with θ = ⌊1.93h + 14⌋: wⱼ ← clip(wⱼ + t·xⱼ), t = ±1 the real outcome. Storage is N(h+1)·8 bits, linear in h, whereas a gshare table needs to double for every extra history bit. Because y is a weighted sum, the perceptron can only learn *linearly separable* functions of the history.

# 3. Data

We use the CBP2025 training traces (AArch64 instruction traces). The training set is 78 GB, so we took only the **int** category (37 traces) and, from it, five chosen by the reference TAGE-SC-L MPKI so that they span easy to hard: int_26 (1.24), int_23 (3.36), int_0 (5.02), int_1 (11.56), int_21 (24.77) (`data/reference_results_training_set.csv`, MPKI over the second half of each 40M-instruction run; we verified these values). A Numba parser decodes the variable-length binary records, keeps conditional branches (type 3) and stores `pc`, `taken` and the instruction index; it is cross-checked against a pure-Python reference parser, tested for independence from read-chunk size, and fails loudly on misaligned data. **Each trace is truncated at 20M instructions** to bound run time.

| trace | cond. branches | static branches | taken rate | TAGE MPKI |
|---|---|---|---|---|
| int_21 | 4,554,723 | 161 | 30.2% | 24.77 |
| int_1 | 3,539,968 | 40 | 42.2% | 11.56 |
| int_0 | 3,146,710 | 302 | 40.7% | 5.02 |
| int_23 | 2,659,877 | 705 | 33.6% | 3.36 |
| int_26 | 1,062,663 | 1,451 | 28.1% | 1.24 |

(`results/int_eda_summary.csv`; figures `int_eda_taken_rate_hist.png`, `int_eda_exec_counts.png`.) Most dynamic branches are strongly biased, and a few static branches dominate execution. Only these five int traces appear in results; sample traces and media_0 were used only for development.

# 4. Method

**Simulator.** Each predictor is a Numba kernel that walks the branch stream once, doing predict → compare → update, and returns its prediction for every branch. **Warm-up:** only branches in the second half of the trace (`instr_idx ≥ n_instr/2`) are scored (CBP convention). With *taken* as the positive class we report TP/FP/TN/FN, accuracy, misprediction rate, precision, recall, F1, specificity and **MPKI** (mispredictions per 1000 instructions of the scored window). Per static branch we record executions, mispredictions, taken rate and flip rate.

**Predictors.** Always-taken, bimodal, gshare and the perceptron (as in §2), all written from scratch; the perceptron uses clipped integers in [−128, 127]. Unit tests on tiny hand-checked sequences and synthetic streams (constant, alternating, XOR) pass (11 tests).

**Sweeps.** Perceptron: h ∈ {4, 8, 12, 16, 24, 32, 48, 64}, N ∈ {64 … 4096}, θ multiplier ∈ {0.5, 1, 1.5, 2} × the paper's θ; bimodal and gshare: 2^k counters, k = 10…20, over matching budgets (`results/sweep.csv`, 1,230 runs).

# 5. Results

## 5.1 Baselines at about 4 KB

Misprediction rate (`results/baselines.csv`; bimodal and gshare 4 KB, perceptron N = 256, h = 16 = 4.25 KB):

| trace | always-taken | bimodal | gshare | perceptron | perceptron MPKI |
|---|---|---|---|---|---|
| int_26 | 74.0% | 8.2% | 7.0% | 5.2% | 2.79 |
| int_23 | 66.4% | 7.5% | 4.8% | 4.1% | 5.49 |
| int_0 | 59.5% | 5.5% | 5.2% | 4.2% | 6.76 |
| int_1 | 58.0% | 12.6% | 9.8% | 9.4% | 16.65 |
| int_21 | 69.8% | 12.6% | 12.9% | 11.6% | 26.42 |

The perceptron is best on all five traces and every predictor is worse on int_21 than int_26. **One expected ordering fails:** on int_21 gshare is slightly worse than bimodal. We did not test the cause; a plausible explanation is that int_21's hard branches depend on data rather than history, so spreading each branch over many history-indexed counters only dilutes training. (Our MPKI values use a 20M-instruction trace, so they are not directly comparable with the reference TAGE numbers.)

## 5.2 Budget, history length and θ

![Misprediction vs hardware budget, averaged over the five traces](../figures/budget_vs_mr.png)

Best configuration under each budget (mean misprediction over traces): at ≤ 4 KB perceptron 6.8% vs gshare 7.9% vs bimodal 9.3%; at ≤ 16 KB 6.3%, 7.2%, 9.2%; at ≤ 64 KB 6.1%, 6.9%, 9.2%. The perceptron at 0.8 KB (8.0%) matches gshare at about 4 KB (7.9%). Bimodal plateaus because it ignores history. This reproduces the paper's qualitative result.

![Misprediction vs history length at fixed budget](../figures/history_vs_mr.png)

At ≤ 16 KB (θ × 1), h = 4 gives 8.0%, h = 16 6.7%, h = 32 6.4%, h = 48 6.3% and h = 64 6.5%: longer history helps until the fixed budget leaves too few rows.

![Effect of the θ multiplier](../figures/theta_effect.png)

At N = 512, h = 16 the multipliers 0.5/1/1.5/2 give 6.85/6.74/6.76/6.80%. The paper's θ is best, but the effect is only about 0.1 point at this scale. With θ = 0 (h = 16, N = 256) the rate rises from 5.1% to 6.8% on int_26 and from 11.6% to 13.9% on int_21.

## 5.3 Does the perceptron help more on hard programs?

![Perceptron gain over gshare vs program difficulty (≤ 4 KB)](../figures/difficulty_gain.png)

The gain (gshare − perceptron, percentage points) is 1.31 (int_26), 1.25 (int_23), 1.02 (int_0), 1.64 (int_1) and 1.31 (int_21) (`results/difficulty_gain.csv`). It is positive everywhere but shows **no trend with difficulty**; with five points we claim nothing more.

## 5.4 What the weights look at

![|weight| by history position for the ten most executed branches](../figures/weight_heatmap.png)

In int_0 the weights concentrate on the first few history positions (a couple of branches have strong weights at positions 2–3); in int_21 they spread over many positions, some far back. The perceptron therefore picks out a few specific past branches, which differ between programs.

## 5.5 Linear separability on synthetic data

For a branch C = A XOR B executed right after random branches A and B (`results/xor_demo.csv`) the accuracy on C is 0.499 (perceptron, h = 8), 0.505 (h = 32), 0.560 (bimodal) and 0.951 (gshare). The perceptron stays at chance because XOR is not linearly separable; gshare memorises one counter per history pattern.

# 6. Offline machine learning

For the 20 static branches with most perceptron mispredictions (10 from int_21, 6 from int_1, 3 from int_23, 1 from int_0; `results/offline_branches.csv`) we built one row per execution: the last 32 global outcomes (0/1) as features, *taken* as label. The split is **time-ordered** (first 70% train, last 30% test; at most the 30,000 most recent rows of each, and 10,000 for SVC and kNN); a random split would let the model train on executions that come after the test ones with near-identical histories. Cross-validation uses `TimeSeriesSplit(5)`; `GridSearchCV` tunes logistic regression (C), kNN (k) and the decision tree (depth). All seeds are 0. The online perceptron's predictions on the same test executions are included.

| model | accuracy | precision | recall | F1 |
|---|---|---|---|---|
| XGBoost | 0.768 | 0.684 | 0.612 | 0.634 |
| MLP | 0.756 | 0.661 | 0.614 | 0.629 |
| Decision tree | 0.760 | 0.667 | 0.615 | 0.627 |
| Random forest | 0.758 | 0.666 | 0.606 | 0.626 |
| kNN | 0.747 | 0.638 | 0.610 | 0.615 |
| SVC (RBF) | 0.760 | 0.688 | 0.586 | 0.606 |
| Online perceptron (8-bit) | 0.764 | 0.648 | 0.583 | 0.594 |
| Bernoulli NB | 0.685 | 0.605 | 0.637 | 0.592 |
| Logistic regression | 0.752 | 0.631 | 0.566 | 0.575 |
| Linear SVC | 0.753 | 0.634 | 0.560 | 0.571 |
| AdaBoost | 0.749 | 0.625 | 0.560 | 0.569 |
| Majority class | 0.682 | 0.294 | 0.450 | 0.353 |

(Means over the 20 branches, `results/offline.csv`.) Offline models see all training data at once with unlimited memory; the hardware perceptron learns online with 8-bit weights. The gap between them is small: the best offline model is only 0.4 points of accuracy (0.768 vs 0.764) and 4 points of F1 above the online perceptron, which in fact beats the offline linear models in accuracy because it keeps learning during the test period. These hardest branches are largely data-dependent, so no model using only branch history gets far above the majority baseline.

**Linear separability on real branches.** Comparing the best linear model (online perceptron, logistic regression, linear SVC) with the best non-linear one per branch (`results/separability.csv`), the largest gap is 4.7 points (int_21, `0x2a3344`: 0.715 vs 0.762); five of the 20 branches exceed 3 points and none exceed 5. For that branch the three most important history bits (positions 6, 12, 16) give an additive-looking truth table (taken rate rising from 0.46 to 0.82 as more of them are set), not an XOR pattern (`results/separability_table.csv`, `figures/separability.png`). **We therefore did not find a real XOR-like branch**; the XOR failure is demonstrated only on synthetic data (§5.5).

![Best linear vs best non-linear model, and the key-bit truth table](../figures/separability.png)

# 7. Clustering and regression

**Clustering.** We pooled the 537 static branches with ≥ 1000 scored executions from the five traces. Features: taken rate, flip rate (fraction of consecutive executions that differ), log₁₀ executions, misprediction rate under bimodal, gshare and perceptron (4 KB), and perceptron gain over bimodal; all standardised. The trace name is not a feature.

* **Ward hierarchical:** silhouette is highest at k = 2 (0.578). Cluster 2 (456 branches): flip rate 0.03, bimodal miss 2.1%; these are *biased/easy* branches. Cluster 1 (81 branches): flip rate 0.40, bimodal miss 33%, gshare 24%, perceptron 21.5%; these are *frequently switching, hard* branches, where history helps a lot (11 points over bimodal) yet they remain hard.
* **DBSCAN** (min_samples = 5, eps = 1.62 from the elbow of the k-distance plot): a main cluster of 514 biased branches, a small cluster of 10 branches (flip rate 0.58; bimodal miss 30.7% but gshare 1.8% and perceptron 2.0%; *history-correlated*, solved by history-based predictors; from int_23 and int_26 only) and 13 noise points. Silhouette excluding noise: 0.535.
* **Across traces:** both Ward clusters contain branches from every trace (`results/cluster_by_trace_ward.csv`), so behaviour types are universal; the share of hard branches varies (int_21: 35 of 87; int_23: 15 of 278).

![Ward and DBSCAN clusters on the first two principal components, and coloured by trace](../figures/cluster_pca.png)

**Regression.** Misprediction of the perceptron (θ × 1) was regressed on log₂ N, h (and their product in the polynomial model) with whole configurations held out (210 train, 70 test rows; `results/regression.csv`). Held-out R²: linear 0.03; degree-2 polynomial 0.04; polynomial + the trace's TAGE MPKI 0.91; polynomial + per-trace dummies 0.98. The program being run explains nearly all variance in misprediction; budget and history length have real but comparatively small effects (§5.2).

![Regression: predicted vs actual and residuals on held-out configurations](../figures/regression_residuals.png)

# 8. Limitations

* Integer workloads only (five of 37 int traces); no FP, media or web traces.
* Traces truncated to 20M instructions, so our scored window (instructions 10M–20M) differs from the reference's, and MPKI is not comparable with the published TAGE numbers.
* ARM (AArch64) traces; only conditional-branch outcomes are used as history (no path or local history); no indirect branches.
* The perceptron has no aliasing mitigation and uses a single global history. Baselines are simple; state-of-the-art predictors (TAGE) are much better.
* Offline models are not hardware-realisable and used at most 30,000 training rows per branch (10,000 for SVC and kNN); each branch is evaluated on a single time-ordered split.
* With five traces, trends such as "gain vs difficulty" cannot be established statistically.
* Hard branches are mostly data-dependent, so conclusions about history-only models do not carry over to predictors that see data values.
* The cause of gshare losing to bimodal on int_21 was not tested.
* Clustering used only k = 2 as the data-supported Ward cut; finer clusters were not named.

# 9. Conclusion

A from-scratch perceptron predictor beats bimodal and gshare at equal hardware budget on all five int traces (6.8% vs 7.9% vs 9.3% mean misprediction at ≤ 4 KB), by 1.0–1.6 points over gshare regardless of program difficulty, with a best history of about 24–48 bits. It cannot learn XOR (0.50 on synthetic XOR where gshare reaches 0.95), but in real traces the largest linear-vs-non-linear gap on the hardest branches was only 4.7 points and the best offline model barely outperforms the online perceptron: the hardest branches depend on data, not on branch history. Branches fall into universal behaviour types (biased, hard, history-correlated), and program identity, not hardware parameters, explains most of the variance in misprediction.

# 10. References

1. D. A. Jiménez and C. Lin, "Dynamic Branch Prediction with Perceptrons," HPCA, 2001.
2. CBP2025 (Championship Branch Prediction), <https://github.com/ramisheikh/cbp2025>.
3. J. E. Smith, "A Study of Branch Prediction Strategies," ISCA, 1981.
4. S. McFarling, "Combining Branch Predictors," DEC WRL Technical Note TN-36, 1993.

# 11. Appendix: syllabus mapping

| UML501 unit | Where |
|---|---|
| Data collection / pre-processing | trace parsing, ±1 encoding, dataset construction, truncation |
| Classification and evaluation | every predictor is a classifier; confusion matrix, precision/recall/F1, sensitivity/specificity |
| Perceptron / MLP / neural networks | core predictor, MLP in the offline comparison |
| k-NN, SVM, Naïve Bayes, decision trees | offline comparison |
| Ensembles (bagging / boosting) | random forest, AdaBoost, XGBoost |
| Cross-validation / tuning | TimeSeriesSplit, GridSearchCV |
| Clustering (hierarchical, density-based) | Ward and DBSCAN on branch behaviour |
| Regression | misprediction vs budget and history |
| Association rules | not covered |
