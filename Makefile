# Rebuild every result and figure from the parsed traces in data/parsed/.
PY = PYTHONPATH=src .venv/bin/python
TRACES = int_21_trace int_1_trace int_0_trace int_23_trace int_26_trace

.PHONY: all test eda baselines sweep figures offline separability cluster regress
all: test eda baselines sweep figures offline separability cluster regress

test:
	PYTHONPATH=src .venv/bin/python -m pytest tests -q
	$(PY) tests/test_media.py
	$(PY) src/synthetic.py

eda:
	$(PY) src/eda.py --out-prefix int_ $(addprefix data/parsed/,$(addsuffix .npz,$(TRACES)))

baselines:
	$(PY) src/sim.py --traces $(TRACES)

sweep:
	$(PY) src/sweep.py --traces $(TRACES)

figures:
	$(PY) src/figures.py

offline:
	$(PY) src/offline.py --traces $(TRACES)

separability:
	$(PY) src/separability.py

cluster:
	$(PY) src/cluster.py --traces $(TRACES)

regress:
	$(PY) src/regress.py
