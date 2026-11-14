"""Branch predictors as Numba kernels.

Every kernel takes the whole branch stream (pc, taken) and walks it once:
predict -> compare with the real outcome -> update its own state. It returns
the prediction made for each branch (1 = taken), so scoring is done elsewhere.
"""
import numpy as np
from numba import njit

W_MIN, W_MAX = -128, 127  # 8-bit signed weights


def paper_theta(h):
    """Training threshold from Jimenez & Lin: floor(1.93*h + 14)."""
    return int(1.93 * h + 14)


def budget_bits(kind, n, h=0):
    """Hardware storage in bits: 2-bit counters, or 8-bit weights (h history + 1 bias)."""
    return n * 2 if kind in ("bimodal", "gshare") else n * (h + 1) * 8


@njit(cache=True)
def run_always_taken(pc, taken):
    """Static predictor: always guess 'taken'. Loops make this right about half the time."""
    return np.ones(len(pc), np.uint8)


@njit(cache=True)
def run_bimodal(pc, taken, n_entries):
    """A table of 2-bit saturating counters indexed by the branch address.

    Counter 0-1 means 'not taken', 2-3 means 'taken'. A taken branch moves the
    counter up, a not-taken one moves it down, so one odd outcome (a loop exit)
    does not flip a strongly biased branch.
    """
    table = np.full(n_entries, 2, np.uint8)
    pred = np.empty(len(pc), np.uint8)
    for i in range(len(pc)):
        j = (pc[i] >> np.uint64(2)) % np.uint64(n_entries)
        c = table[j]
        pred[i] = 1 if c >= 2 else 0
        if taken[i]:
            if c < 3:
                table[j] = c + 1
        elif c > 0:
            table[j] = c - 1
    return pred


@njit(cache=True)
def run_gshare(pc, taken, n_entries):
    """Bimodal table, but indexed by (address XOR global history).

    The global history register holds the last log2(n_entries) outcomes of all
    branches. XOR-ing it into the index lets the same branch use different
    counters depending on what happened just before, which captures
    correlation between branches while using the whole table evenly.
    """
    mask = np.uint64(n_entries - 1)  # n_entries must be a power of two
    table = np.full(n_entries, 2, np.uint8)
    pred = np.empty(len(pc), np.uint8)
    ghr = np.uint64(0)
    for i in range(len(pc)):
        j = ((pc[i] >> np.uint64(2)) ^ ghr) & mask
        c = table[j]
        pred[i] = 1 if c >= 2 else 0
        if taken[i]:
            if c < 3:
                table[j] = c + 1
        elif c > 0:
            table[j] = c - 1
        ghr = ((ghr << np.uint64(1)) | np.uint64(taken[i])) & mask
    return pred


@njit(cache=True)
def run_perceptron(pc, taken, n_rows, h, theta):
    """One perceptron (a row of h+1 weights) per branch address.

    Inputs are the last h global outcomes as +1/-1, plus a constant bias input
    of 1. Output y = bias + sum(w_j * x_j); predict taken if y >= 0. The weights
    are nudged toward the real outcome only when the prediction was wrong or
    |y| <= theta (not yet confident), so a well-trained row stops changing.
    Returns (predictions, final weight table).
    """
    W = np.zeros((n_rows, h + 1), np.int16)
    x = -np.ones(h, np.int16)  # history, newest first; start as 'not taken'
    pred = np.empty(len(pc), np.uint8)
    for i in range(len(pc)):
        row = W[(pc[i] >> np.uint64(2)) % np.uint64(n_rows)]
        y = np.int32(row[0])
        for j in range(h):
            y += np.int32(row[j + 1]) * np.int32(x[j])
        p = 1 if y >= 0 else 0
        pred[i] = p
        t = 1 if taken[i] else -1
        if p != taken[i] or abs(y) <= theta:
            row[0] = min(W_MAX, max(W_MIN, row[0] + t))
            for j in range(h):
                row[j + 1] = min(W_MAX, max(W_MIN, row[j + 1] + t * x[j]))
        for j in range(h - 1, 0, -1):
            x[j] = x[j - 1]
        x[0] = t
    return pred, W
