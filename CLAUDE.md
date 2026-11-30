# CLAUDE.md — UML501 Perceptron Branch Predictor

You (Claude Code) are building this whole project end to end for Uday, a 3rd-year CS student at Thapar University. **Uday has explicitly asked you to do all the work.** When you finish, he must be able to explain every part in his viva, so the learning material in §8 is a required deliverable, not an extra.

**Deadline: Monday 16 Nov 2026.** Work on the critical path first (§3). Don't polish anything until the whole pipeline runs end to end.

---

## 1. What the project is

CPUs guess which way each conditional branch (an `if` or loop test) will go before the result is known. A wrong guess costs about 15–20 cycles. The classic predictor uses 2-bit saturating counters. Jiménez & Lin ("Dynamic Branch Prediction with Perceptrons", HPCA 2001) instead used one **perceptron per branch**, fed the global history of recent branch outcomes as ±1 inputs. It predicts better and its cost grows linearly with history length.

This project:
1. Parses real CBP2025 program traces.
2. Simulates classic predictors and a perceptron predictor written from scratch.
3. Compares them against offline scikit-learn models on the hardest branches.
4. Shows where linear models fail (XOR-like branches).
5. Clusters branches by behaviour.
6. Fits a regression of misprediction rate against hardware budget.

It's a **Machine Learning course project** (UML501, Thapar University). It earns marks by covering syllabus units, so every analysis must clearly map to one (§9). Rule of thumb: **cut data size, never cut analyses.**

### Core algorithm (must be from scratch; do not use `sklearn.linear_model.Perceptron` for the predictor)
- History `x[1..h]` ∈ {−1,+1} (+1 = taken), plus bias input `x[0] = 1`.
- Weight table `W` of shape `(N, h+1)`, int8-range integers clipped to [−128, 127].
- Row `i = (pc >> 2) % N`. Output `y = W[i,0] + Σ_j W[i,j]·x[j]`. Predict taken if `y ≥ 0`.
- Train on every branch if the prediction was wrong **or** `|y| ≤ θ`: `W[i,j] += t·x[j]` (t = ±1 actual outcome, with x[0] = 1), then clip.
- θ = ⌊1.93·h + 14⌋ (the paper's value). Shift the actual outcome into the history afterwards.
- Hardware budget = N·(h+1)·8 bits.

---

## 2. State of the repo (checked 14 Nov 2026)

Done (Phase 1, on dev traces only):
- `src/parse_trace.py` — Numba parser for CBP2025 AArch64 traces. Keeps conditional branches (type 3) and writes `.npz` with `pc` (uint64), `taken` (uint8), `instr_idx` (uint64), `n_instr`, `hit_eof`. Caps at 20M instructions per trace. Validated: sample_int has 997,301 instructions, 128,874 conditional branches, 303 static PCs, 52.7% taken.
- `tests/test_media.py` — cross-checks against a pure-Python reference parser, plus chunk-boundary and invariant tests. Run with `PYTHONPATH=src .venv/bin/python tests/test_media.py`.
- `src/eda.py` — produces `results/eda_summary.csv`, `figures/eda_taken_rate_hist.png` and `figures/eda_exec_counts.png`.
- `data/parsed/`: `media_0_trace.npz`, `sample_int_trace.npz`, `sample_fp_trace.npz`.
- Two git commits so far ("Phase-1 Completed", "Modification/reversal to phase 1").

**Not done:** the main dataset (CBP2025 **int** traces) was never downloaded. Everything from Phase 2 onwards is unwritten. `report/` is empty.

Clutter (ask Uday before deleting anything):
- `src/fetch_traces.sh` — an old script that downloaded compress/fp/infra archives. Superseded; don't run it.
- `data/raw/media.tar.xz` (≈410 MB) and `data/raw/compress.tar.xz53x070nl.part` (≈730 MB partial download). These can go to free disk space.

---

## 3. Execution order and priorities

Use a task list and keep `PROGRESS.md` (§10) updated so a new session can resume.

**Run the trace download (Phase 1b) in the background immediately, and build Phases 2–3 on `media_0_trace` and `sample_int_trace` while it runs.** Write every script to take trace names or paths as arguments, so switching to the int traces is just a re-run.

| # | Phase | Must have | Cut first if short on time |
|---|---|---|---|
| 1b | Int traces | ≥ 3 traces parsed (int_21, int_0, int_26) | int_1, int_23 |
| 2 | Simulator + baselines | always-taken, bimodal, gshare, all metrics | — |
| 3 | Perceptron + sweeps | XOR test, budget plot, history-length plot, difficulty plot, weight heatmap | θ-multiplier grid → {1×} plus one extra |
| 4 | Offline ML | ≥ 10 hardest branches, all model families, time-ordered split | GridSearch on 2 models only; XGBoost |
| 5 | Clustering + regression | Ward + DBSCAN with silhouette; linear + polynomial regression | — |
| 6 | Report + learning material | `report/report.md` (+ PDF), `docs/LEARN.md` | Polishing |

If the int traces truly can't be obtained (see §4), finish everything on `media_0` + `sample_int` + `sample_fp`, label it clearly in the report, and tell Uday. Don't stall the pipeline waiting on data.

---

## 4. Phase 1b — Get the int traces

*Syllabus: data collection, pre-processing.*

- Training-set Google Drive folder (CBP2025 README): `https://drive.google.com/drive/folders/10CL13RGDW3zn-Dx7L0ineRvl7EpRsZDW`. It holds per-category archives; we want only **`int.tar.xz`** (≈4.7 GB, 37 traces). **Never download the whole folder (78 GB).**
- Find int.tar.xz's file ID without downloading anything, e.g. `gdown.download_folder(id=..., skip_download=True)` from `.venv/bin/python` (gdown 6.4.2 is installed). Then run `gdown` on that one file into `data/raw/` in the background.
- If gdown fails (Drive quota, DNS, captcha), retry once. Then **stop and ask Uday to download `int.tar.xz` in his browser into `data/raw/`**, and carry on with dev traces in the meantime.
- Check free disk space first (`df -h .`). You need ≈5 GB for the archive plus extracted traces.
- List the archive contents (`tar -tf`) to confirm the real file names. Extract these five in one pass, then ask Uday whether to delete the archive.

| Trace | TAGE-SC-L MPKI (CBP reference) | Role |
|---|---|---|
| int_21 | 24.8 | hardest in the whole training set |
| int_1 | 11.6 | hard |
| int_0 | 5.0 | medium |
| int_23 | 3.4 | median of the int set |
| int_26 | 1.2 | easy |

- Fetch `reference_results_training_set.csv` from `https://raw.githubusercontent.com/ramisheikh/cbp2025/main/reference_results_training_set.csv` and **verify the MPKI values above**. Save it as `data/reference_results_training_set.csv`. Its MPKI column becomes an x-axis later.
- Parse: `.venv/bin/python src/parse_trace.py <the five .gz files>` (20M-instruction cap).
- Re-run EDA on the int traces only. Extend `eda.py` so it takes file arguments and adds a `tage_mpki` column. Keep the dev-trace EDA output separately; don't overwrite it in place.
- **Main results use only the int traces.** Sample traces and media_0 are for development and tests and must not appear in result tables.

---

## 5. Phase 2 — Simulator + baselines (`src/predictors.py`, `src/sim.py`)

*Syllabus: classification, performance evaluation.*

Design for speed and readability. Each predictor is a Numba `@njit` kernel that takes the full branch stream and returns per-branch predictions:

```python
run_bimodal(pc, taken, n_entries) -> pred (uint8 array)
run_gshare(pc, taken, n_entries) -> pred
run_perceptron(pc, taken, n_rows, h, theta) -> pred, W   # W kept for the heatmap
```

Each kernel runs predict → compare → update in one loop and keeps its own global history. Write a short Python docstring for each explaining the hardware idea in plain words.

- **Always-taken:** predicts 1 every time.
- **Bimodal:** N 2-bit counters (0–3, initialised to 2, weakly taken). Index `(pc >> 2) % N`. Predict taken if counter ≥ 2.
- **gshare:** index `((pc >> 2) ^ ghr) % N`, where `ghr` holds the last log2(N) outcomes.

`sim.py` scores the predictions:
- **Warm-up:** score only branches with `instr_idx ≥ n_instr // 2` (the CBP convention).
- Metrics, with "taken" as the positive class: TP/FP/TN/FN, accuracy, misprediction rate, precision, recall, F1, specificity, and **MPKI** = mispredictions / (instructions in the scored window) × 1000.
- Per-static-branch stats: executions, mispredictions, taken rate, flip rate. Phases 4–5 need these.
- CLI: `python src/sim.py --traces ... --predictors ...` → `results/baselines.csv`.

**Sanity checks (assert or print):**
- Misprediction rate ordering: always-taken > bimodal > gshare on every trace, at a reasonable budget.
- Every predictor does worse on int_21 than on int_26.
- If a check fails, investigate. Don't hide it.

Commit.

---

## 6. Phase 3 — Perceptron + sweeps

*Syllabus: perceptron, neural networks; the "from scratch" component.*

### 6.1 Implement and test (`tests/test_predictors.py`, plain asserts, runnable with pytest)
Synthetic streams for unit tests (they are also report material):
1. An always-taken branch is learned almost immediately.
2. An alternating T/N branch is learned from history.
3. Branch C = XOR(A, B), where A and B are random branches executed just before C. **The perceptron should stay near 50% on C**, while a 2-level table / MLP can learn it. Save the numbers; this is the linear-separability demo.

Also test bimodal and gshare on tiny hand-checked sequences.

### 6.2 Sweeps (`src/sweep.py` → `results/sweep.csv`)
- Perceptron grid: h ∈ {4, 8, 12, 16, 24, 32, 48, 64}; N ∈ {64, 128, …, 4096}; θ multiplier ∈ {0.5, 1, 1.5, 2} × the paper's θ.
- gshare and bimodal: 2^k entries over a matching range of budgets.
- Columns: `trace, predictor, h, N, theta, budget_kb, mr, mpki, f1, precision, recall`.
- Watch the machine: Uday's M3 MacBook Air (16 GB) runs hot. Run sweeps sequentially or with at most 4 processes, print progress, and cache results so a restart resumes instead of recomputing.

### 6.3 Figures (`figures/`)
- `budget_vs_mr.png` — misprediction vs budget (KB, log x-axis), perceptron (best h per budget) vs gshare vs bimodal, averaged over traces. This replicates the paper.
- `history_vs_mr.png` — misprediction vs h at a fixed budget (e.g. 4 KB and 16 KB).
- `difficulty_gain.png` — perceptron's improvement over gshare at equal budget vs TAGE MPKI, one point per trace. Question it answers: "does the perceptron help more on hard programs?"
- `theta_effect.png` — the θ multiplier's effect, at small scale.
- `weight_heatmap.png` — |W[i, 1..h]| by history position for the ~10 most-executed branches of int_21 and int_0. Shows which past branches matter.

Commit.

---

## 7. Phases 4–5 — Offline ML, clustering, regression

### 7.1 Offline ML (`src/offline.py` → `results/offline.csv`)
*Syllabus: LogReg, Naïve Bayes, k-NN, SVM, trees, ensembles, MLP, cross-validation, tuning.*

- Pick the **20 hardest static branches** (most mispredictions under the best perceptron config) across traces. Most will come from int_21 and int_1; that's expected, so note it.
- For each branch: one row per execution. Features = the last h = 32 **global** outcomes (0/1) just before that execution. Label = taken.
- **Time-ordered split:** first 70% train, last 30% test. Use `TimeSeriesSplit` for CV. Never shuffle. Explain in LEARN.md that a random split leaks the future.
- Models: LogisticRegression, BernoulliNB, kNN, LinearSVC, SVC(RBF), DecisionTree, RandomForest, AdaBoost, XGBoost, MLPClassifier.
  - Also include the **online perceptron's predictions on the same test executions** (taken from the full-trace run).
  - Cap training rows (e.g. 20k, most recent) for SVC and kNN if they're slow.
  - XGBoost isn't installed. Try `pip install xgboost` in `.venv`; on macOS it needs `brew install libomp`. If that's a hassle, use `HistGradientBoostingClassifier` and say so in the report.
- Tune 2–3 models with `GridSearchCV(cv=TimeSeriesSplit(5))`.
- Metrics: accuracy, precision, recall, F1, confusion matrix. Seed everything (`random_state=0`).
- Framing for the report: offline models see all the data at once with unlimited memory; the hardware perceptron learns online with 8-bit weights. The gap between them is a result in itself.

### 7.2 Linear separability case study
Find branches where linear models (perceptron, LogReg, LinearSVC) plateau but RBF-SVM, MLP or trees do clearly better. Fit a depth-2 tree (or use feature importances) to find the 2–3 history bits that matter. Print their truth table; it should look XOR-like. Pair this with the synthetic XOR test. Figure: `separability.png`.

### 7.3 Clustering (`src/cluster.py`)
*Syllabus: hierarchical and density-based clustering.*

- Pool static branches from all int traces that executed ≥ 1000 times.
- Features: taken rate, flip rate, log(exec count), misprediction under bimodal / gshare / perceptron, perceptron gain over bimodal.
- Scale with `StandardScaler`. Then run:
  - **Ward hierarchical:** dendrogram → choose k.
  - **DBSCAN:** k-distance plot → choose eps; report the number of noise points.
- Report silhouette for both. Make a PCA 2-D scatter.
- Use the trace name as a *label*, not a feature. Check whether clusters cut across traces (behaviour types are universal) or follow them (each program is its own world). Either answer is a finding.
- Name the clusters from their centroids, e.g. "biased/easy", "loop-like", "history-correlated (perceptron wins)", "data-dependent (everyone fails)". Only use names the data supports.

### 7.4 Regression (`src/regress.py`, small)
*Syllabus: regression.*

From `sweep.csv`, model misprediction ~ log2(N) + h (+ interaction, optionally + trace TAGE MPKI). Fit linear and polynomial regression. Report R² on a held-out split and show a residual plot.

Commit after each.

---

## 8. Learning material for Uday (required)

Uday learns this **after** you finish. Write for a smart student who knows Python and basic ML but not computer architecture.

### `docs/LEARN.md` — a guided walkthrough to read top to bottom
1. **Branch prediction in plain words.** Use the assembly-line analogy: the pipeline keeps working, so it must guess. Explain why a guess is a binary classification, what the features are (history) and what the label is (taken).
2. **The predictors, simplest to hardest:** always-taken → 2-bit counter (draw the state machine in ASCII) → gshare (why XOR with history) → perceptron. Walk through a tiny worked example of y, the prediction and the weight update by hand.
3. **Tour of each file in reading order.** For each: what it does, why it's designed that way, the 5–10 lines that matter (with line refs), and one "try this" command that shows it working.
4. **The parser.** Answer these five questions from `parse_trace.py`:
   1. Why shift each byte left by `8*k` when building the PC?
   2. What are the `if p + ... > n: break` checks for, and what does `tail` do?
   3. Why is the output array sized `len(buf) // 12 + 1` when an ALU instruction can be 11 bytes? *Check this claim against the record layout yourself and explain the real minimum record size. If the comment in the code is wrong, say so, and verify the sizing is still safe.*
   4. Why does leftover data at end-of-file mean the parse was misaligned?
   5. Why does the chunk-boundary test use chunk sizes 4096 and 100,003?
5. **Each result.** What the figure shows, what number to quote, and *why* it came out that way.
6. **Exercises.** 5–8 small hands-on changes Uday can make to confirm he understands, e.g. "set θ = 0 and re-run; predict what happens first". Put answers in a collapsed section at the end.
7. **Viva Q&A**, at least these, answered in 3–6 sentences each, using his actual numbers:
   - Why is branch prediction a classification problem? What are the features and labels?
   - Why the margin θ? What happens if θ = 0?
   - Why can't a perceptron learn XOR? Show it on our data.
   - Why a time-based split? Why F1 and not just accuracy?
   - Why only int traces, and how were they chosen?
   - How was DBSCAN's eps picked? What do the clusters mean?
   - Why not put an MLP or a random forest in a CPU?
   - Why score only the second half of each trace?
   - What would you do with more time?
8. **One-page cheat sheet** of key numbers and definitions to revise the night before.

### In the code
Docstrings explain *why*, not just what. Keep functions short. Prefer clear code over clever code. No dead code, and no commented-out experiments.

### `notebooks/02_results.ipynb`
Loads the CSVs and regenerates every figure, with short markdown cells, so Uday can demo live in the viva. It must run top to bottom quickly without re-running sweeps.

---

## 9. Report (`report/report.md` → also export `report/report.pdf` or `.docx` with pandoc if available; ask Uday which format the course wants if unsure)

Outline:
1. Introduction for non-architects.
2. Background: 2-bit counters, gshare, perceptron.
3. Data: CBP2025 int traces chosen by difficulty, parsing, truncation, EDA.
4. Method: simulator, warm-up, metrics, predictors.
5. Results: budget, history-length, difficulty, θ and heatmap figures.
6. Offline ML + linear separability.
7. Clustering + regression.
8. Limitations: integer workloads only; 5 traces truncated to 20M instructions; ARM only; conditional-branch history only; offline models aren't hardware-realisable; anything else you discover.
9. Conclusion.
10. References.
11. Appendix: syllabus mapping.

Syllabus mapping to put in the appendix (and to keep in mind throughout):

| UML501 unit | Where |
|---|---|
| Data collection / pre-processing | trace parsing, ±1 encoding, dataset construction, truncation |
| Classification + evaluation | every predictor is a classifier; confusion matrix, precision/recall/F1, sensitivity/specificity |
| Perceptron / MLP / neural networks | core predictor, MLP in offline comparison |
| k-NN, SVM, Naïve Bayes, decision trees | offline comparison |
| Ensembles (bagging / boosting) | random forest, AdaBoost / XGBoost |
| Cross-validation / tuning | TimeSeriesSplit, GridSearchCV |
| Clustering (hierarchical, density-based) | branch behaviour clusters |
| Regression | misprediction vs budget |
| Association rules | not covered (say so honestly) |

References: Jiménez & Lin, HPCA 2001; CBP2025 (github.com/ramisheikh/cbp2025); J. E. Smith, ISCA 1981 (2-bit counters); S. McFarling, DEC WRL TN-36, 1993 (gshare).

---

## 10. Working rules

- **Environment:** macOS on Apple silicon. Always use `.venv/bin/python` (numpy, numba, pandas, scikit-learn, scipy, matplotlib, jupyter and gdown are installed). Install anything missing into `.venv`.
- **Run from the repo root.** Paths are relative: `data/`, `results/`, `figures/`, `src/`.
- **Never fabricate or hand-type results.** Every number in the report and LEARN.md must come from a file in `results/`. If a result contradicts the expectations above (e.g. the perceptron doesn't beat gshare at small budgets), report it honestly and explain it. That is still a good result.
- **Plots:** readable at report size, labelled axes with units, one message per figure stated in the title. Save PNGs at dpi=150.
- **Reproducibility:** `make all` or a `run_all.sh` that rebuilds results and figures from the parsed `.npz` files, plus a top-level `README.md` with setup and run commands.
- **Git:** commit after each phase with a clear message. `data/raw`, `data/parsed`, `traces` and `.venv` are already git-ignored; keep it that way.
- **Ask Uday before:** deleting files, downloading anything over 5 GB, or changing scope.
- **`PROGRESS.md`:** keep a short checklist of phases, the current state, key numbers so far, and open issues. Update it after each phase. If a session restarts, read it first.
- **Finish by:** running all tests, regenerating all figures from scratch, and re-reading the report against `results/` to check every number. Then tell Uday where to start reading (`docs/LEARN.md`).
