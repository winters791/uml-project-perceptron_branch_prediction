"""Run predictors over parsed traces and score them.

Scoring convention (CBP): only branches in the second half of the trace count,
so predictors get the first half to warm up their tables.
"""
import argparse
import os

import numpy as np
import pandas as pd

import predictors as P

PARSED = "data/parsed"


def load_trace(name_or_path):
    path = name_or_path if name_or_path.endswith(".npz") else os.path.join(PARSED, name_or_path + ".npz")
    z = np.load(path)
    return z["pc"], z["taken"], z["instr_idx"], int(z["n_instr"])


def scored_mask(instr_idx, n_instr):
    """True for branches in the second half of the trace (after warm-up)."""
    return instr_idx >= n_instr // 2


def metrics(pred, taken, mask, n_instr):
    """Confusion-matrix metrics on the scored window; 'taken' is the positive class."""
    p, t = pred[mask].astype(bool), taken[mask].astype(bool)
    tp, fp = int((p & t).sum()), int((p & ~t).sum())
    tn, fn = int((~p & ~t).sum()), int((~p & t).sum())
    n = tp + fp + tn + fn
    div = lambda a, b: a / b if b else 0.0
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    window = n_instr - n_instr // 2
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, branches=n, accuracy=div(tp + tn, n),
                mr=div(fp + fn, n), precision=prec, recall=rec, f1=div(2 * prec * rec, prec + rec),
                specificity=div(tn, tn + fp), mpki=1000 * (fp + fn) / window)


def per_branch_stats(pc, taken, pred, mask):
    """Per static branch (scored window): executions, mispredictions, taken rate, flip rate."""
    pcs, taken, pred = pc[mask], taken[mask], pred[mask]
    u, inv, cnt = np.unique(pcs, return_inverse=True, return_counts=True)
    miss = np.bincount(inv, weights=(pred != taken), minlength=len(u))
    rate = np.bincount(inv, weights=taken, minlength=len(u)) / cnt
    order = np.argsort(inv, kind="stable")  # groups executions per branch, time order kept
    t_sorted, g = taken[order].astype(np.int8), inv[order]
    flips = (np.diff(t_sorted) != 0) & (g[1:] == g[:-1])
    flip = np.bincount(g[1:][flips], minlength=len(u)) / np.maximum(cnt - 1, 1)
    return pd.DataFrame(dict(pc=u, execs=cnt, misses=miss.astype(np.int64), taken_rate=rate, flip_rate=flip))


def run_predictor(kind, pc, taken, n=0, h=0, theta=0):
    if kind == "always_taken":
        return P.run_always_taken(pc, taken)
    if kind == "bimodal":
        return P.run_bimodal(pc, taken, n)
    if kind == "gshare":
        return P.run_gshare(pc, taken, n)
    if kind == "perceptron":
        return P.run_perceptron(pc, taken, n, h, theta)[0]
    raise ValueError(kind)


def default_configs(budget_kb):
    """Baseline configs at roughly equal storage: counters are 2 bits, weights 8 bits."""
    n = int(budget_kb * 1024 * 8 // 2)
    n = 1 << (n.bit_length() - 1)
    h = 16
    rows = max(1, int(budget_kb * 1024 * 8 // ((h + 1) * 8)))
    return dict(always_taken=dict(), bimodal=dict(n=n), gshare=dict(n=n),
                perceptron=dict(n=rows, h=h, theta=P.paper_theta(h)))


def check_ordering(df):
    """Sanity checks from the project brief; prints a warning instead of hiding failures."""
    ok = True
    for tr, g in df.groupby("trace"):
        m = g.set_index("predictor")["mr"]
        if not (m["always_taken"] > m["bimodal"] > m["gshare"]):
            print(f"WARNING {tr}: expected always_taken > bimodal > gshare, got {m.round(4).to_dict()}")
            ok = False
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True, help="names in data/parsed or .npz paths")
    ap.add_argument("--predictors", nargs="+", default=["always_taken", "bimodal", "gshare", "perceptron"])
    ap.add_argument("--budget-kb", type=float, default=4.0)
    ap.add_argument("-o", "--out", default="results/baselines.csv")
    a = ap.parse_args()
    cfg = default_configs(a.budget_kb)
    rows = []
    for tr in a.traces:
        pc, taken, idx, n_instr = load_trace(tr)
        mask = scored_mask(idx, n_instr)
        for kind in a.predictors:
            pred = run_predictor(kind, pc, taken, **cfg[kind])
            rows.append(dict(trace=os.path.basename(tr).removesuffix(".npz"), predictor=kind, **cfg[kind],
                             **metrics(pred, taken, mask, n_instr)))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df[["trace", "predictor", "mr", "mpki", "f1", "precision", "recall"]].round(4).to_string(index=False))
    if {"always_taken", "bimodal", "gshare"} <= set(a.predictors):
        check_ordering(df)


if __name__ == "__main__":
    main()
