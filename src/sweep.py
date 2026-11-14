"""Grid sweep of predictor configs over traces -> results/sweep.csv.

Resumable: configs already in the output file are skipped, and rows are
appended as they finish, so a stopped run continues where it left off.
"""
import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import predictors as P
import sim

H_GRID = [4, 8, 12, 16, 24, 32, 48, 64]
N_GRID = [64, 128, 256, 512, 1024, 2048, 4096]
THETA_MULT = [0.5, 1, 1.5, 2]
K_GRID = range(10, 21)  # gshare/bimodal: 2^k counters (0.25 KB .. 256 KB)
COLS = ["trace", "predictor", "h", "N", "theta_mult", "theta", "budget_kb", "mr", "mpki", "f1", "precision", "recall"]

_cache = {}


def _trace(name):
    if name not in _cache:
        pc, taken, idx, n_instr = sim.load_trace(name)
        _cache.clear()
        _cache[name] = (pc, taken, sim.scored_mask(idx, n_instr), n_instr)
    return _cache[name]


def run_one(task):
    trace, kind, n, h, mult = task
    pc, taken, mask, n_instr = _trace(trace)
    theta = int(mult * P.paper_theta(h)) if kind == "perceptron" else 0
    pred = sim.run_predictor(kind, pc, taken, n=n, h=h, theta=theta)
    m = sim.metrics(pred, taken, mask, n_instr)
    return dict(trace=trace, predictor=kind, h=h, N=n, theta_mult=mult if kind == "perceptron" else 0, theta=theta,
                budget_kb=P.budget_bits(kind, n, h) / 8 / 1024, **{k: m[k] for k in ("mr", "mpki", "f1", "precision", "recall")})


def tasks_for(trace, theta_mult):
    for h, n, mult in itertools.product(H_GRID, N_GRID, theta_mult):
        yield trace, "perceptron", n, h, mult
    for k in K_GRID:
        yield trace, "bimodal", 1 << k, 0, 0
        yield trace, "gshare", 1 << k, 0, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("-o", "--out", default="results/sweep.csv")
    ap.add_argument("--workers", type=int, default=3, help="processes (keep <= 4: the laptop runs hot)")
    ap.add_argument("--theta-mult", type=float, nargs="+", default=THETA_MULT)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        d = pd.read_csv(a.out)
        done = set(zip(d.trace, d.predictor, d.N, d.h, d.theta_mult))
    new = not os.path.exists(a.out)
    for trace in a.traces:
        todo = [t for t in tasks_for(trace, a.theta_mult) if (t[0], t[1], t[2], t[3], t[4]) not in done]
        print(f"{trace}: {len(todo)} configs to run", flush=True)
        with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
            if new:
                f.write(",".join(COLS) + "\n")
                new = False
            for i, row in enumerate(ex.map(run_one, todo, chunksize=4), 1):
                f.write(",".join(str(row[c]) for c in COLS) + "\n")
                f.flush()
                if i % 25 == 0:
                    print(f"  {trace}: {i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
