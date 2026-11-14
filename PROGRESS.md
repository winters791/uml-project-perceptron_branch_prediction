# PROGRESS (updated 14 Nov 2026)

All phases done and run on the five int traces (int_21, int_1, int_0, int_23, int_26; 20M-instruction cap).

- [x] 1b: int traces extracted from `data/raw/int.tar.xz`, parsed, reference MPKI verified
- [x] 2: predictors, simulator, `results/baselines.csv`
- [x] 3: 11 tests pass; `results/sweep.csv` (1,230 runs); figures: budget, history, theta, difficulty, heatmap
- [x] 4: `results/offline.csv` (20 branches x 12 models), separability study
- [x] 5: clustering (Ward k=2, DBSCAN eps 1.62), regression
- [x] 6: `report/report.md` + `.pdf` (via Chrome headless; no pandoc), `docs/LEARN.md`, `notebooks/02_results.ipynb` (executes in ~4 s), README, Makefile

Key numbers: 4 KB mean misprediction bimodal 9.3% / gshare 7.9% / perceptron 6.8%; XOR demo perceptron 0.50 vs gshare 0.95; offline best F1 0.634 (XGBoost) vs online perceptron 0.594.

Honest findings to remember: gshare is worse than bimodal on int_21; perceptron gain over gshare has no trend with difficulty; no real XOR-like branch found (max linear/non-linear gap 4.7 pts); regression R² is tiny without a per-trace term.

Open: delete `data/raw/int.tar.xz`, `media.tar.xz`, `compress...part` and `src/fetch_traces.sh` only if Uday agrees. The 20M cap means my scored window (10M-20M instr) differs from the CBP reference.
