# PROGRESS (updated 14 Nov 2026)

- [x] Phase 1: parser, EDA on dev traces
- [~] Phase 1b: `int.tar.xz` downloading to `data/raw/` (gdown, ~5 GB, background). Then extract int_21/1/0/23/26, parse, EDA.
- [x] Phase 2 code: `src/predictors.py`, `src/sim.py` (tested on dev traces only)
- [x] Phase 3 code: tests (11 pass), `src/sweep.py`, `src/figures.py`, `src/synthetic.py` (XOR demo: perceptron 0.50 on C, gshare 0.95)
- [x] Phase 4-5 code: `src/offline.py`, `separability.py`, `cluster.py`, `regress.py` (smoke-tested on dev traces)
- [ ] Run everything on the int traces (`make all` once traces are parsed)
- [ ] Phase 6: report, docs/LEARN.md, notebooks/02_results.ipynb, README

Notes
- xgboost works (brew libomp installed).
- Parser output-array comment fixed: cap = len//12+1 is safe because only *conditional branch* records (min 12 bytes) are stored.
- Main results use only the five int traces. Dev traces were used only for smoke tests (no dev results saved).

Open issues: none yet.
