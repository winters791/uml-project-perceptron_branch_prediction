# PROGRESS (updated 30 Nov 2026)

All phases done and run on the five int traces (int_21, int_1, int_0, int_23, int_26; 20M-instruction cap).

- [x] 1b: int traces extracted from `data/raw/int.tar.xz`, parsed, reference MPKI verified
- [x] 2: predictors, simulator, `results/baselines.csv`
- [x] 3: 11 tests pass; `results/sweep.csv` (1,230 runs); figures: budget, history, theta, difficulty, heatmap
- [x] 4: `results/offline.csv` (20 branches x 12 models), separability study
- [x] 5: clustering (Ward k=2, DBSCAN eps 1.62), regression
- [x] 6: `docs/LEARN.md`, `notebooks/02_results.ipynb` (executes in ~4 s), README, Makefile
- [x] 7: final report `report/UML501_Perceptron_Branch_Prediction_Report.pdf` (25 pages, 19 of main content), LaTeX source in `report/latex/` using the TIET class from the SE report. Title page: Udaypratap Singh 1024030698 and Prateek Malpani 1024030340, group 3C41, submitted to Mrs. Reeta. Literature facts verified (Jiménez & Lin abstract: 10.1% over gshare at 4 KB on SPEC 2000; AMD Zen uses a hashed perceptron).
- [x] 8: 15-slide deck `presentation/UML501_Perceptron_Branch_Prediction.pptx`, same design as the SE deck, built by `presentation/build_presentation.js` from `presentation/data.json` (exported from `results/`). Fixed two rounding slips found while exporting (bimodal int_21 12.5%, int_23 7.4%) in the report and LEARN.md.

Key numbers: 4 KB mean misprediction bimodal 9.3% / gshare 7.9% / perceptron 6.8%; XOR demo perceptron 0.50 vs gshare 0.95; offline best F1 0.634 (XGBoost) vs online perceptron 0.594.

Honest findings to remember: gshare is worse than bimodal on int_21; perceptron gain over gshare has no trend with difficulty; no real XOR-like branch found (max linear/non-linear gap 4.7 pts); regression R² is tiny without a per-trace term.

Cleanup done (30 Nov): deleted `data/raw/int_extract`, `src/fetch_traces.sh` and the old draft `report/report.{md,pdf,html}`. Open: Keep `data/raw/media/` because `tests/test_media.py` reads it. The 20M cap means the scored window (10M-20M instr) differs from the CBP reference.
