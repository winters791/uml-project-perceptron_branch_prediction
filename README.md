# UML501: Perceptron branch predictor on CBP2025 traces

Simulates always-taken, bimodal, gshare and a from-scratch perceptron predictor (Jimenez & Lin, HPCA 2001)
on CBP2025 integer traces, compares them with offline scikit-learn models, clusters branches by behaviour and
regresses misprediction on hardware budget. Start reading at `docs/LEARN.md`.

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install numpy numba pandas scikit-learn scipy matplotlib jupyter gdown pytest xgboost
brew install libomp          # macOS, needed by xgboost
```

## Run (from the repo root)
```bash
.venv/bin/python src/parse_trace.py data/raw/int/int_21_trace.gz   # repeat for int_1, int_0, int_23, int_26
make all                     # tests, EDA, baselines, sweeps, figures, offline ML, clustering, regression
```
Individual targets: `make test|eda|baselines|sweep|figures|offline|separability|cluster|regress`.
The sweep is resumable (rows are appended to `results/sweep.csv`).

## Report
The submitted report is `report/UML501_Perceptron_Branch_Prediction_Report.pdf`, built from `report/latex/main.tex`
(TIET class `tietreport.cls`, figures copied from `figures/`). To rebuild it:
```bash
cd report/latex && tectonic -X compile main.tex && cp main.pdf ../UML501_Perceptron_Branch_Prediction_Report.pdf
```

## Presentation
`presentation/UML501_Perceptron_Branch_Prediction.pptx` (15 slides). Chart data in `presentation/data.json` comes from `results/`. To rebuild:
```bash
cd presentation && npm install && node build_presentation.js
```
