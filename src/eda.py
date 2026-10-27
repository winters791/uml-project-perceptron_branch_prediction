"""EDA over data/parsed/*.npz: summary table + per-branch taken-rate histogram + exec-count curve."""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(path):
    z = np.load(path)
    return z["pc"], z["taken"], int(z["n_instr"])


def summarise(files):
    rows, per_branch = [], {}
    for f in files:
        name = os.path.basename(f)[:-4]
        pc, taken, n = load(f)
        u, inv, cnt = np.unique(pc, return_inverse=True, return_counts=True)
        rate = np.bincount(inv, weights=taken) / cnt
        per_branch[name] = (cnt, rate)
        rows.append(dict(trace=name, instructions=n, cond_branches=len(pc), static_branches=len(u),
                         branches_per_1k=1000 * len(pc) / n, taken_rate=taken.mean()))
    return pd.DataFrame(rows), per_branch


def plots(per_branch, outdir="figures"):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (cnt, rate) in per_branch.items():
        ax.hist(rate, bins=20, range=(0, 1), weights=cnt / cnt.sum(), alpha=0.6, label=name)
    ax.set(xlabel="per-branch taken rate", ylabel="fraction of dynamic branches",
           title="Most dynamic branches are strongly biased")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/eda_taken_rate_hist.png", dpi=150)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (cnt, _) in per_branch.items():
        ax.plot(np.sort(cnt)[::-1], label=name)
    ax.set(yscale="log", xlabel="static branch rank", ylabel="execution count",
           title="A few static branches dominate execution")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/eda_exec_counts.png", dpi=150)


if __name__ == "__main__":
    df, pb = summarise(sorted(glob.glob("data/parsed/*.npz")))
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/eda_summary.csv", index=False)
    print(df.to_string(index=False))
    plots(pb)
