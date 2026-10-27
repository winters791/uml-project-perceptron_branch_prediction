"""Branch predictors as Numba kernels.

Every kernel has the same contract: given the conditional-branch stream (pc, taken) it
replays predict -> update for each branch in order and returns the prediction made
*before* each outcome was revealed (uint8, 1 = taken). Each predictor owns its own state
(counter table / global history), created fresh per call.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def always_taken(pc, taken):
    return np.ones(len(pc), np.uint8)


@njit(cache=True)
def bimodal(pc, taken, n_entries):
    """Table of 2-bit saturating counters indexed by (pc >> 2) % n_entries."""
    table = np.full(n_entries, 2, np.int8)  # weakly taken
    pred = np.empty(len(pc), np.uint8)
    for t in range(len(pc)):
        i = (pc[t] >> np.uint64(2)) % np.uint64(n_entries)
        c = table[i]
        pred[t] = 1 if c >= 2 else 0
        if taken[t]:
            if c < 3:
                table[i] = c + 1
        elif c > 0:
            table[i] = c - 1
    return pred


@njit(cache=True)
def gshare(pc, taken, k):
    """2^k 2-bit counters indexed by ((pc >> 2) ^ last-k-outcomes) % 2^k."""
    size = np.uint64(1) << np.uint64(k)
    mask = size - np.uint64(1)
    table = np.full(size, 2, np.int8)
    hist = np.uint64(0)
    pred = np.empty(len(pc), np.uint8)
    for t in range(len(pc)):
        i = ((pc[t] >> np.uint64(2)) ^ hist) & mask
        c = table[i]
        pred[t] = 1 if c >= 2 else 0
        if taken[t]:
            if c < 3:
                table[i] = c + 1
        elif c > 0:
            table[i] = c - 1
        hist = ((hist << np.uint64(1)) | np.uint64(taken[t])) & mask
    return pred
