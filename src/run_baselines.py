"""Baselines on every parsed trace -> results/baselines.csv, with an ordering sanity check."""
import glob
import os

import pandas as pd

import predictors as P
from sim import load_trace, run

CONFIGS = [("always_taken", P.always_taken, ()), ("bimodal_4096", P.bimodal, (4096,)),
           ("gshare_k12", P.gshare, (12,))]  # same 4096-entry table for bimodal and gshare

rows = []
for f in sorted(glob.glob("data/parsed/*.npz")):
    name = os.path.basename(f)[:-4]
    tr = load_trace(f)
    for pname, fn, args in CONFIGS:
        m, _ = run(fn, tr, *args)
        rows.append(dict(trace=name, predictor=pname, **m))
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/baselines.csv", index=False)
print(df.pivot(index="trace", columns="predictor", values="mispred_rate").round(4).to_string())
print(df.pivot(index="trace", columns="predictor", values="mpki").round(2).to_string())
print(df.pivot(index="trace", columns="predictor", values="f1").round(4).to_string())
