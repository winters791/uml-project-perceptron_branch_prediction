"""Simulator: replay a parsed trace through a predictor kernel and compute metrics.

Warm-up convention (CBP): the whole trace is run so predictors train, but only branches
in the second half of the instruction stream (instr_idx >= n_instr / 2) are scored.
"""
import numpy as np
import pandas as pd


def load_trace(path):
    z = np.load(path)
    return z["pc"], z["taken"], z["instr_idx"], int(z["n_instr"])


def evaluate(pred, pc, taken, instr_idx, n_instr, warmup=True):
    """Return (metrics dict, per-static-branch DataFrame) for a prediction array."""
    scored = instr_idx >= n_instr // 2 if warmup else np.ones(len(pc), bool)
    n_scored_instr = n_instr - n_instr // 2 if warmup else n_instr
    p, y = pred[scored].astype(bool), taken[scored].astype(bool)
    tp, fp = int((p & y).sum()), int((p & ~y).sum())
    tn, fn = int((~p & ~y).sum()), int((~p & y).sum())
    n = tp + fp + tn + fn
    miss = fp + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    m = dict(branches=n, TP=tp, FP=fp, TN=tn, FN=fn,
             accuracy=(tp + tn) / n, mispred_rate=miss / n,
             precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
             mpki=1000 * miss / n_scored_instr)
    u, inv = np.unique(pc[scored], return_inverse=True)
    per = pd.DataFrame(dict(pc=u, execs=np.bincount(inv),
                            mispreds=np.bincount(inv, weights=(p != y)).astype(int),
                            taken=np.bincount(inv, weights=y).astype(int)))
    return m, per


def run(predictor, trace, *args, warmup=True, **kw):
    """predictor(pc, taken, *args) -> uint8 predictions; trace = load_trace(...) tuple."""
    pc, taken, idx, n_instr = trace
    return evaluate(predictor(pc, taken, *args, **kw), pc, taken, idx, n_instr, warmup)
