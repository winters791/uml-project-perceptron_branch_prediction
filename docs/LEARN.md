# LEARN.md — read this top to bottom before the viva

All numbers below come from files in `results/` (the file is named where it matters). Main results use only five CBP2025 **int** traces (int_21, int_1, int_0, int_23, int_26), each cut at 20M instructions.

---

## 1. Branch prediction in plain words

A CPU works like an assembly line: while instruction *k* is being finished, instructions *k+1, k+2, …* are already being fetched. An `if` or loop test (a **conditional branch**) decides which instruction comes next, but its answer is only known late. So the CPU **guesses**, keeps the line moving, and if the guess was wrong it throws away the work done on the wrong path (about 15–20 cycles lost).

That guess is a **binary classification**:
- **label:** taken (1) or not taken (0)
- **features:** things known before the branch resolves: the branch's address (PC) and the **history** of recent branch outcomes
- **constraint:** it must be decided in a fraction of a clock cycle with a few KB of memory, and it learns **online**, one branch at a time, forever.

Positive class = "taken". Misprediction rate = 1 − accuracy. **MPKI** = mispredictions per 1000 instructions, the architecture community's headline number.

## 2. The predictors, simplest to hardest

**Always-taken.** Predict 1 every time. Our int traces are only 28–42% taken, so it is wrong 58–74% of the time (`results/baselines.csv`).

**2-bit counter (bimodal).** One counter per table slot, slot = `(pc>>2) % N`. A counter remembers a *tendency*:

```
        taken            taken            taken            taken
   +----------+     +----------+     +----------+     +----------+
   |  0       | --> |  1       | --> |  2       | --> |  3       | --(stay)
   | strong NT|     | weak NT  |     | weak T   |     | strong T |
   +----------+     +----------+     +----------+     +----------+
        ^ not taken      ^ not taken      ^ not taken      ^ not taken
   (stay at 0 on NT)     (counters 0,1 predict NOT TAKEN; 2,3 predict TAKEN)
```
Why 2 bits and not 1? A loop branch is taken 99 times then not taken once. A 1-bit predictor is wrong twice per loop (at the exit and at the next entry); a 2-bit counter only once.

**gshare.** Same counters, but the slot is `((pc>>2) XOR global_history) % N`. The global history register holds the last log2(N) outcomes of *all* branches. The same branch now uses different counters depending on what happened just before, so correlations ("if the previous branch was taken, this one is too") are learned. XOR rather than concatenation mixes both into the index without making the table bigger and spreads entries evenly.

**Perceptron** (Jiménez & Lin 2001). One row of weights per branch slot. Inputs are the last *h* outcomes as **+1/−1**, plus a bias input fixed at 1.

`y = w0 + w1·x1 + … + wh·xh`; predict taken if `y ≥ 0`. Train only if the prediction was wrong **or** `|y| ≤ θ` (not yet confident), with `θ = ⌊1.93h + 14⌋`: `w_j += t·x_j` where t = +1 if taken else −1; weights clipped to [−128, 127] (8-bit).

*Hand example* (h = 3, so θ = ⌊1.93·3+14⌋ = 19). Row: `w0=2, w=[3, −1, 2]`. History `x=[+1, −1, +1]`.
- y = 2 + 3·1 + (−1)(−1) + 2·1 = **8** ≥ 0 → predict **taken**.
- Suppose it was actually **not taken** (t = −1). Wrong, so train: `w0 = 1`, `w1 = 3 + (−1)(+1) = 2`, `w2 = −1 + (−1)(−1) = 0`, `w3 = 2 + (−1)(+1) = 1`.
- Same history again: y = 1 + 2 − 0 + 1 = **4**. Moved toward not-taken (8 → 4), no overshoot.
- A large positive weight means "when that past branch was taken, I tend to be taken". A large negative weight means the opposite. Weights near 0 mean irrelevant. This is why the heatmap (§5) is readable.

**Why θ.** Without it, training stops as soon as the sign is right, so weights stay tiny and a few noisy outcomes flip the prediction. With θ the row keeps building a margin (like an SVM margin). Too big a θ keeps overwriting weights on noise.

**Budget.** Counters: N × 2 bits. Perceptron: N × (h+1) × 8 bits. Cost grows **linearly** in h; gshare's table must **double** per extra history bit, which is the paper's point.

## 3. Tour of each file (reading order)

| File | What | Try this |
|---|---|---|
| `src/parse_trace.py` | Decodes the binary trace, keeps conditional branches | `PYTHONPATH=src .venv/bin/python tests/test_media.py` |
| `src/eda.py` | Summary tables + two EDA figures | `.venv/bin/python src/eda.py` (prints table) |
| `src/predictors.py` | The four Numba kernels | `PYTHONPATH=src .venv/bin/python -m pytest tests -q` |
| `src/sim.py` | Runs a predictor, scores second half, per-branch stats | `PYTHONPATH=src .venv/bin/python src/sim.py --traces int_26_trace` |
| `src/synthetic.py` | Synthetic streams, XOR demo | `PYTHONPATH=src .venv/bin/python src/synthetic.py` |
| `src/sweep.py` | Grid over h, N, θ → `results/sweep.csv` | `make sweep` (resumes; instant if complete) |
| `src/figures.py` | The five sweep figures | `make figures` |
| `src/offline.py` | 11 sklearn models on the 20 hardest branches | `make offline` (~10 min) |
| `src/separability.py` | Linear vs non-linear gap + truth table | `make separability` |
| `src/cluster.py` | Ward + DBSCAN on branches | `make cluster` |
| `src/regress.py` | Misprediction ~ log2 N + h | `make regress` |

**`predictors.py`** — the lines that matter:
- `run_perceptron` (line 78). The dot product loop computes y; `if p != taken[i] or abs(y) <= theta:` (line 98) is the whole training rule; `min(W_MAX, max(W_MIN, …))` is the 8-bit clip; the shifting loop at the end pushes the newest outcome into the history. It is Numba `@njit` so a 5M-branch trace takes about a second.
- `run_gshare` (line 52): the one line `j = ((pc>>2) ^ ghr) & mask`, and the history update `ghr = ((ghr<<1)|taken) & mask`.
- Predict → compare → update happen in one loop, in that order. Predictions must use the state *before* the update, otherwise the predictor would be cheating.

**`sim.py`** — `scored_mask` (line 23) is the warm-up rule: only branches with `instr_idx ≥ n_instr//2` count. `metrics` (line 28) builds TP/FP/TN/FN with taken = positive and MPKI = misses / scored instructions × 1000. `per_branch_stats` (line 42) gives per static branch the executions, misses, taken rate and **flip rate** (fraction of consecutive executions whose outcome differs): the feature for clustering.

**`offline.py`** — `history_features` (line 34) builds the 32 previous global outcomes before each execution; `build_dataset` (line 40) does the time-ordered 70/30 split. No shuffling anywhere.

**`sweep.py`** — `tasks_for` lists the grid; rows are appended to the CSV as they finish, so interrupting is safe.

## 4. The parser (`src/parse_trace.py`)

Record layout: `pc(8) type(1) [load/store extras] [branch: taken(1) + target(8) if taken] n_in(1) in_regs n_out(1) out_regs, then one value per output register (8 bytes, or 16 bytes if the register id is 32–63, i.e. vector registers)`.

1. **Why shift each byte left by `8*k`?** (line 40) The PC is stored as 8 separate bytes, little-endian: byte 0 is the least significant. Byte *k* is worth 256^k = 2^(8k), so `byte << 8k` puts it in the right place; OR-ing the eight shifted bytes assembles the 64-bit integer. (Same as `struct.unpack("<Q")`, which the test's reference parser uses.)
2. **What are the `if p + … > n: break` checks and `tail`?** (lines 36–73, 89, 106) The file is read in 32 MB chunks, so a record can be cut in half at the chunk end. Before each field we check the bytes are really there; if not, we stop at the **start of that record** (`pos` is only advanced after a whole record is parsed). The unparsed bytes are saved in `tail` and glued to the front of the next chunk.
3. **Why `len(buf)//12 + 1`?** (line 97) An ALU record with no registers can indeed be as short as 11 bytes (pc 8 + type 1 + n_in 1 + n_out 1), so the comment "shortest possible record is 12 bytes" was wrong as written for *all* records. But the output arrays hold **only conditional branches**, and a branch record also carries the `taken` byte, so its minimum is 12 bytes (a taken branch is 20+). So the number of branches ≤ len/12 and the sizing **is safe**; I corrected the comment to say so. (Numba does no bounds checking, so an undersized array would silently corrupt memory, which is why this matters.)
4. **Why does leftover data at end-of-file mean misalignment?** (line 108) A valid file is a whole number of records. If the parser reaches EOF with bytes left that do not complete a record, the parser's idea of where records start has drifted (a wrong size for some field), because a correct parse ends exactly on a record boundary.
5. **Why chunk sizes 4096 and 100,003?** (`tests/test_media.py`) We want records to straddle chunk boundaries as often as possible, to exercise the `tail` logic. 4096 is tiny (many boundaries). 100,003 is prime, so boundaries land at many different offsets inside records instead of repeating a pattern. Output must equal the 32 MB-chunk parse; the test passes.

Real numbers (`results/int_eda_summary.csv`): int_21 has 4.55M conditional branches from only 161 static branches; int_1 has 40 static branches; int_26 has 1,451.

## 5. Each result

Always quote the file it came from.

**Baselines (`results/baselines.csv`, ~4 KB each, misprediction rate).**

| trace (TAGE MPKI) | always-taken | bimodal | gshare | perceptron |
|---|---|---|---|---|
| int_26 (1.24) | 74.0% | 8.2% | 7.0% | **5.2%** |
| int_23 (3.36) | 66.4% | 7.4% | 4.8% | **4.1%** |
| int_0 (5.02) | 59.5% | 5.5% | 5.2% | **4.2%** |
| int_1 (11.56) | 58.0% | 12.6% | 9.8% | **9.4%** |
| int_21 (24.77) | 69.8% | 12.5% | 12.9% | **11.6%** |

The perceptron wins on all five. **A surprise:** on int_21 gshare (12.9%) is slightly *worse* than bimodal (12.5%); my own sanity check flagged it and I left it in. Plausible reason (not tested): int_21's hard branches are data-dependent, so the global history is mostly noise, and spreading each branch over many history-dependent counters dilutes training. Don't present this as proven.

**`figures/budget_vs_mr.png`** — misprediction vs budget, averaged over the five traces (`results/sweep.csv`). Best config at each budget: at ≤4 KB perceptron 6.8% (h=24, N=128, 3.1 KB) vs gshare 7.9% vs bimodal 9.3%; at ≤16 KB 6.3% vs 7.2% vs 9.2%; at ≤64 KB 6.1% vs 6.9% vs 9.2%. Bimodal goes flat at ~9.2% because it has no history: more counters cannot fix information it does not use. This replicates the paper's message. Note the perceptron already at 0.8 KB (8.0%) matches gshare at ~4 KB (7.9%).

**`figures/history_vs_mr.png`** — at ≤16 KB with θ×1: h=4 → 8.0%, h=16 → 6.7%, h=32 → 6.4%, h=48 → 6.3%, h=64 → 6.5%. Longer history helps until the table gets too small (fewer rows, more aliasing) at fixed budget.

**`figures/theta_effect.png`** — at N=512, h=16: θ×0.5 → 6.85%, ×1 → 6.74%, ×1.5 → 6.76%, ×2 → 6.80%. The paper's θ is the best of the four, but the differences are small (~0.1 pt) at this scale.

**`figures/difficulty_gain.png`** (`results/difficulty_gain.csv`) — gshare minus perceptron at ≤4 KB, in percentage points: int_26 1.31, int_23 1.25, int_0 1.02, int_1 **1.64**, int_21 1.31. Answer to "does the perceptron help more on hard programs?": **no clear trend**; it helps by 1.0–1.6 points everywhere. With only five points do not claim more.

**`figures/weight_heatmap.png`** — |W| by history position for the 10 most executed branches of int_21 and int_0 (h=32, N=1024). In int_0 the weights concentrate on the first ~7 positions (very recent branches), with strong peaks at positions 2–3 for a couple of branches. In int_21 weight spreads over many positions, including some far back (e.g. one branch peaks around positions 10–13). So behaviour depends on a few specific past branches, and they differ by program.

**XOR demo (`results/xor_demo.csv`).** Branch C = A XOR B right after random A, B. Accuracy on C: perceptron h=8 **0.499**, h=32 **0.505** (coin flip), bimodal 0.560, gshare 0.951. A perceptron computes a weighted sum then a threshold, i.e. a straight line (hyperplane) in input space. XOR's truth table has T when exactly one input is T; no single line separates {(+,−),(−,+)} from {(+,+),(−,−)}. gshare keeps a counter per *pattern* so it simply memorises the table. The unit test `test_xor_is_not_linearly_learnable` asserts this.

**Offline ML (`results/offline.csv`, `results/offline_branches.csv`).** The 20 hardest static branches by perceptron mispredictions: 10 from int_21, 6 from int_1, 3 from int_23, 1 from int_0 (as expected: hard traces dominate; int_26 contributes none). Each branch: ≤30k most-recent training rows from the first 70%, test = last 30% (≤30k rows), 32 global-history features. Means over the 20 branches:

| model | accuracy | F1 |
|---|---|---|
| XGBoost | 0.768 | 0.634 |
| MLP | 0.756 | 0.629 |
| DecisionTree | 0.760 | 0.627 |
| RandomForest | 0.758 | 0.626 |
| kNN | 0.747 | 0.615 |
| SVC (RBF) | 0.760 | 0.606 |
| **Online perceptron** | 0.764 | 0.594 |
| BernoulliNB | 0.685 | 0.592 |
| LogisticRegression | 0.752 | 0.575 |
| LinearSVC | 0.753 | 0.571 |
| AdaBoost | 0.749 | 0.569 |
| Majority class | 0.682 | 0.353 |

Read this carefully: the best offline model beats the online 8-bit perceptron by only ~0.4 points of accuracy (0.768 vs 0.764) and 4 points of F1 (0.634 vs 0.594). These hardest branches are mostly **data-dependent** (their outcome depends on program data, not on branch history), so *no* model on history alone gets far past the majority class. And the online perceptron beats the offline linear models (0.764 vs 0.752–0.753) because it keeps learning during the test period, while offline models are frozen after training. Tuning (`GridSearchCV` + `TimeSeriesSplit(5)` on LogReg C, kNN k, tree depth) chose different values on different branches (e.g. tree depth 8 for 10 branches, 16 for 6).

**Linear separability (`results/separability.csv`, `figures/separability.png`).** Honest result: on real branches the gap between the best linear and best non-linear model is **small: the largest is 4.7 points** (int_21 `0x2a3344`: 0.715 → 0.762); 5 of 20 branches exceed 3 points, none exceed 5. Its key history bits are 6, 12, 16, and the truth table (`results/separability_table.csv`) looks **additive** (more of those bits = more taken: 0.46 → 0.82), not XOR-like. So the clean XOR proof is the **synthetic** test; real branches show only mild non-linearity. Don't claim to have found XOR in real data.

**Clustering (`results/cluster_*.csv`).** 537 static branches with ≥1000 scored executions pooled over the five traces. Features: taken rate, flip rate, log10(executions), misprediction rate under bimodal / gshare / perceptron, and perceptron gain over bimodal; standardised.
- **Ward:** silhouette is highest at **k = 2** (0.578). Cluster 2 (456 branches): flip rate 0.03, bimodal miss 2.1% — **biased/easy**. Cluster 1 (81 branches): flip rate 0.40, bimodal miss 33%, gshare 24%, perceptron 21.5% — **hard / frequently switching**, where history helps a lot (perceptron gains 11 pts over bimodal) but they stay hard.
- **DBSCAN** (min_samples 5, eps = 1.62 from the k-distance elbow): main cluster of 514 biased branches, a **tiny cluster of 10** (flip rate 0.58, bimodal miss 30.7%, but gshare 1.8% and perceptron 2.0%: **pattern/history-correlated branches that history-based predictors solve**, found only in int_23 and int_26), and **13 noise points** (flip 0.45, perceptron miss 10.5%). Silhouette (excluding noise) 0.535.
- **Across traces?** Both Ward clusters contain branches from **every** trace, so branch *behaviour types are universal*, not program-specific. The share of "hard" branches differs: int_21 has 35 of 87 (40%), int_23 15 of 278 (5%).
- k=2 is a coarse answer; silhouette for k=6 is 0.526 and I did not name finer clusters since I did not inspect them.

**Regression (`results/regression.csv`, held-out configs, θ×1 only, 210 train / 70 test rows).** misprediction ~ log2 N + h: R² = **0.03**. Degree-2 polynomial: **0.04**. Add TAGE MPKI: **0.91**. Add per-trace dummies instead: **0.98**. Meaning: which *program* you run explains nearly all variance; the hardware knobs move misprediction by comparatively little (a few points) inside a program. The residual plot shows the linear fit is bad for the first (low-R²) models. This is a result, not a failure, but say what it means: budget/history are real effects (see §5 figures), just small compared to program difficulty.

## 6. Exercises

1. Set θ = 0 (`P.run_perceptron(pc, taken, 256, 16, 0)`) on int_26. Predict whether the rate goes up or down, then run it.
2. In `tests/test_predictors.py`, change the alternating-branch test to use a bimodal predictor. Predict the accuracy first.
3. Re-run `python src/synthetic.py` with `xor_demo` using h=2 in the perceptron. Does the answer change? Why not?
4. Change `H = 32` in `offline.py` to 8 and re-run on one trace. Predict which models lose the most.
5. In `offline.py` replace the time split with a shuffled `train_test_split`. Predict whether scores go up or down, and which direction is the lie.
6. Edit the weight clip to [−8, 7] (4-bit) and check budget vs misprediction. Predict what happens on high-weight branches (see heatmap).
7. Re-run `sim.py` with `--budget-kb 1` and `16`. At which budget is gshare best relative to bimodal?
8. In `cluster.py`, drop `log_execs` from FEATURES. Does the silhouette change?

<details><summary>Answers</summary>

1. **Measured** (h=16, N=256, 4.25 KB): θ=0 → int_26 6.82% vs 5.07% with θ=44; int_21 13.87% vs 11.58%. Training stops once the sign is right, so no margin is built and noise flips predictions: worse by 1.8–2.3 pts.
2. Bimodal can't see history, so it predicts about half correctly. The unit test asserts < 0.6; the perceptron gets > 0.99.
3. Not changed by history length: the perceptron can't represent XOR for any h (it is linear in all inputs). Stays near 50%.
4. Not measured by me; expectation: history-hungry non-linear models lose most, but since linear and online models already get most of the signal from recent bits, differences should be small. Run it and compare against `offline.csv`.
5. Not measured by me. Expected: scores go **up**, and that is the lie: nearby rows are neighbours in time and share nearly identical history windows, so test rows leak into training.
6. Not measured. Expected: weights saturate at ±7, losing resolution for branches that rely on strong weights (e.g. int_0's peaks of ~120).
7. Not measured; the sweep (`results/sweep.csv`) already shows gshare's margin over bimodal growing with budget (e.g. ≤1 KB: 9.2% vs 9.4%; ≤16 KB: 7.2% vs 9.2%).
8. Run it; I have not.
</details>

## 7. Viva Q&A

**Why is branch prediction a classification problem? Features and labels?** Each dynamic branch has a binary outcome (taken / not taken) that must be guessed before it is known. Features: the branch address and the recent history of branch outcomes (we use the last 16–64 global outcomes as ±1). Label: the actual outcome. The only odd parts are that it is online (learn after each example) and that the budget is hardware bits. Evaluated with confusion-matrix metrics, e.g. int_26 perceptron: precision 0.924, recall 0.872, F1 0.898 (`baselines.csv`).

**Why the margin θ? What if θ = 0?** Training only on mistakes leaves weights near the decision boundary: correct but barely, so a few unusual outcomes flip the sign. θ keeps training while |y| is small, building a margin like in an SVM. Measured with θ=0: int_26 6.8% vs 5.1%, int_21 13.9% vs 11.6%. Too large a θ keeps training on noise; in the sweep ×0.5–×2 changed the mean misprediction by only ~0.1 pt (`theta_effect.png`).

**Why can't a perceptron learn XOR? Show it on our data.** A perceptron is a linear threshold unit: it predicts by which side of a hyperplane the input is on. XOR's two classes are interleaved and cannot be split by a line. On the synthetic A/B/C stream: perceptron accuracy on C is 0.499 (h=8) and 0.505 (h=32), gshare 0.951 (`results/xor_demo.csv`). On real traces I did **not** find XOR-like branches: the best linear-vs-non-linear gap was 4.7 points.

**Why a time-based split? Why F1 and not just accuracy?** Predictors only ever see the past; a random split lets the model train on executions after the ones it is tested on, and neighbouring executions have near-identical history, so scores are inflated. F1 balances precision and recall of the taken class; accuracy rewards guessing the majority. In `offline.csv` the majority-class baseline gets 0.682 accuracy but F1 only 0.353.

**Why only int traces and how chosen?** Time and disk (the whole training set is 78 GB) and the course asks for depth over breadth. I took five from the 37 int traces by TAGE-SC-L MPKI so they span easy to hard: int_26 (1.24), int_23 (3.36), int_0 (5.02), int_1 (11.56), int_21 (24.77) (`data/reference_results_training_set.csv`, 50% MPKI column). Limitation: integer programs only; no FP/media/web.

**How was DBSCAN's eps picked? What do the clusters mean?** min_samples=5; I sorted every branch's distance to its 5th nearest neighbour and took the elbow of that curve (the point furthest from the straight line joining the ends), eps = 1.62. Result: 514 biased/easy branches, a 10-branch cluster of history-correlated ones (bimodal fails but gshare/perceptron succeed), 13 noise points. Ward with silhouette picked k = 2: 456 biased vs 81 frequently-switching branches. Both clusters appear in every trace.

**Why not put an MLP or random forest in a CPU?** Prediction must finish in about a cycle and fit a few KB. A forest needs hundreds of comparisons and a lot of memory; an MLP needs many multiplies; training must be incremental. The perceptron needs only adds/subtracts (±1 inputs) and small integer weights, and its size grows linearly with history. In our results the offline models' edge was small anyway (best F1 0.634 vs 0.594 for the online perceptron on the hardest branches).

**Why score only the second half of each trace?** Tables start empty; early mispredictions measure cold-start, not steady-state skill. CBP's convention is to warm up on the first half and score the second. Caveat: I cap traces at 20M instructions, so my "second half" is instructions 10M–20M, not the second half of the original 40M: my MPKI is not directly comparable to the reference file.

**What would I do with more time?** More traces including fp/web/media; full-length traces; add TAGE or a perceptron+gshare hybrid; model aliasing explicitly; per-branch local history; use path history (branch addresses, not just outcomes); a proper study of why gshare loses to bimodal on int_21.

## 8. One-page cheat sheet

- Branch = binary classification, taken = positive class. Wrong guess ≈ 15–20 cycles.
- bimodal: 2-bit counter, index `(pc>>2)%N`, predict taken if ≥2. gshare: index `((pc>>2)^ghr)`. Perceptron: `y = w0 + Σ wj·xj`, x=±1, taken if y≥0; train if wrong or |y|≤θ; θ = ⌊1.93h+14⌋; weights int8 [−128,127]; budget = N(h+1)·8 bits.
- MPKI = misses/instructions×1000, scored on the second half.
- Data: 5 int traces, 20M instr each. TAGE MPKI: int_26 1.24, int_23 3.36, int_0 5.02, int_1 11.56, int_21 24.77.
- 4 KB mean misprediction: bimodal 9.3%, gshare 7.9%, perceptron 6.8% (best config h=24, N=128).
- Perceptron beats gshare by 1.0–1.6 pts on every trace; no trend with difficulty. int_21: gshare (12.9%) > bimodal (12.5%).
- θ=0: int_26 6.8% vs 5.1%.
- XOR: perceptron 0.50, gshare 0.95.
- Offline (20 hardest branches): XGBoost F1 0.634/acc 0.768; online perceptron F1 0.594/acc 0.764; majority F1 0.353. Best linear-vs-nonlinear gap on a real branch: 4.7 pts.
- Clusters: 537 branches; Ward k=2 (sil 0.58): 456 easy, 81 hard; DBSCAN eps 1.62: 514 / 10 / 13 noise. Clusters appear in all traces.
- Regression R² held-out: 0.03 (log2N+h), 0.04 (poly), 0.91 (+TAGE), 0.98 (+trace dummies).
- Time split: first 70% train / last 30% test; random split leaks the future.
- Limits: int only, ARM only, 20M cap, conditional-branch outcome history only, offline models not buildable in hardware.
