"""EDA over parsed traces: summary table + per-branch taken-rate histogram + exec-count curve.

Usage: python src/eda.py [--out-prefix int_] [files.npz ...]   (default: every file in data/parsed)
"""
import argparse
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


def add_tage(df, ref="data/reference_results_training_set.csv"):
    """Attach the CBP reference TAGE-SC-L MPKI (second half of the trace) where known."""
    r = pd.read_csv(ref)
    m = {x.Run: x["50PercMPKI"] for _, x in r.iterrows()}
    df["tage_mpki"] = df.trace.map(m)
    return df


def plots(per_branch, outdir="figures", prefix="eda_"):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (cnt, rate) in per_branch.items():
        ax.hist(rate, bins=20, range=(0, 1), weights=cnt / cnt.sum(), alpha=0.6, label=name)
    ax.set(xlabel="per-branch taken rate", ylabel="fraction of dynamic branches",
           title="Most dynamic branches are strongly biased")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/{prefix}taken_rate_hist.png", dpi=150)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, (cnt, _) in per_branch.items():
        ax.plot(np.sort(cnt)[::-1], label=name)
    ax.set(yscale="log", xlabel="static branch rank", ylabel="execution count",
           title="A few static branches dominate execution")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{outdir}/{prefix}exec_counts.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out-prefix", default="", help="prefix for output names, e.g. int_")
    a = ap.parse_args()
    df, pb = summarise(a.files or sorted(glob.glob("data/parsed/*.npz")))
    df = add_tage(df)
    os.makedirs("results", exist_ok=True)
    name = f"results/{a.out_prefix}eda_summary.csv" if a.out_prefix else "results/eda_summary.csv"
    df.to_csv(name, index=False)
    print(df.to_string(index=False))
    plots(pb, prefix=f"{a.out_prefix}eda_")
