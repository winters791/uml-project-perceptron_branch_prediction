"""Synthetic branch streams for unit tests and the linear-separability demo.

`python src/synthetic.py` writes results/xor_demo.csv.
"""
import os

import numpy as np
import pandas as pd

import predictors as P

PC_A, PC_B, PC_C = 0x1000, 0x2000, 0x3000


def constant_stream(n=2000, value=1, pc=PC_A):
    return np.full(n, pc, np.uint64), np.full(n, value, np.uint8)


def alternating_stream(n=2000, pc=PC_A):
    return np.full(n, pc, np.uint64), (np.arange(n) % 2 == 0).astype(np.uint8)


def xor_stream(n_rounds=20000, seed=0):
    """Rounds of A (random), B (random), C = A XOR B. Returns pc, taken, mask of C executions."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 2, n_rounds), rng.integers(0, 2, n_rounds)
    taken = np.stack([a, b, a ^ b], axis=1).ravel().astype(np.uint8)
    pc = np.tile(np.array([PC_A, PC_B, PC_C], np.uint64), n_rounds)
    return pc, taken, pc == PC_C


def accuracy_on(pred, taken, mask, start=0):
    """Accuracy on masked branches after the first `start` branches (warm-up)."""
    m = mask.copy()
    m[:start] = False
    return float((pred[m] == taken[m]).mean())


def xor_demo(n_rounds=20000):
    pc, taken, c = xor_stream(n_rounds)
    start = len(pc) // 2
    preds = {
        "perceptron_h8": P.run_perceptron(pc, taken, 64, 8, P.paper_theta(8))[0],
        "perceptron_h32": P.run_perceptron(pc, taken, 64, 32, P.paper_theta(32))[0],
        "gshare_h8": P.run_gshare(pc, taken, 256),
        "bimodal": P.run_bimodal(pc, taken, 256),
    }
    rows = [dict(predictor=k, acc_on_C=accuracy_on(v, taken, c, start), acc_on_A_B=accuracy_on(v, taken, ~c, start))
            for k, v in preds.items()]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = xor_demo()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/xor_demo.csv", index=False)
    print(df.round(3).to_string(index=False))
