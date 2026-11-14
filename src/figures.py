"""Figures that come from results/sweep.csv (plus one perceptron re-run for the heatmap)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import predictors as P
import sim

KEY = ["predictor", "h", "N", "theta_mult"]


def mean_over_traces(sw):
    """Average each config over traces so one config is compared across all programs."""
    return sw.groupby(KEY, as_index=False).agg(budget_kb=("budget_kb", "first"), mr=("mr", "mean"), mpki=("mpki", "mean"))


def frontier(d):
    """Best (lowest) misprediction achievable at or under each budget."""
    d = d.sort_values("budget_kb")
    return d.assign(best=d.mr.cummin()).drop_duplicates("best")[["budget_kb", "best"]]


def save(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name), dpi=150)
    plt.close(fig)


def budget_vs_mr(sw, outdir):
    m = mean_over_traces(sw)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for kind, label in [("bimodal", "bimodal"), ("gshare", "gshare"), ("perceptron", "perceptron (best h, theta)")]:
        f = frontier(m[m.predictor == kind])
        ax.step(f.budget_kb, 100 * f.best, where="post", marker="o", ms=3, label=label)
    ax.set(xscale="log", xlabel="hardware budget (KB, log scale)", ylabel="misprediction rate (%)",
           title="Perceptron beats gshare and bimodal at equal budget")
    ax.legend(); ax.grid(alpha=.3)
    save(fig, outdir, "budget_vs_mr.png")


def history_vs_mr(sw, outdir, budgets=(4, 16)):
    m = mean_over_traces(sw)
    p = m[(m.predictor == "perceptron") & (m.theta_mult == 1)]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for b in budgets:
        sel = p[p.budget_kb <= b]
        best = sel.sort_values("budget_kb").groupby("h").tail(1).sort_values("h")
        ax.plot(best.h, 100 * best.mr, marker="o", label=f"budget <= {b} KB")
    ax.set(xlabel="history length h (bits)", ylabel="misprediction rate (%)",
           title="Longer history helps until the table gets too small")
    ax.legend(); ax.grid(alpha=.3)
    save(fig, outdir, "history_vs_mr.png")


def tage_mpki_table(ref_csv="data/reference_results_training_set.csv"):
    r = pd.read_csv(ref_csv)
    return {row.Run.removesuffix("_trace"): row["50PercMPKI"] for _, row in r.iterrows()}


def difficulty_gain(sw, outdir, budget=4.0, tage=None):
    tage = tage or tage_mpki_table()
    rows = []
    for tr, g in sw.groupby("trace"):
        g = g[g.budget_kb <= budget]
        best = lambda k: g[g.predictor == k].mr.min()
        rows.append(dict(trace=tr, tage=tage[tr.removesuffix("_trace")], gain=100 * (best("gshare") - best("perceptron"))))
    d = pd.DataFrame(rows)
    d.to_csv("results/difficulty_gain.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.scatter(d.tage, d.gain)
    for _, r in d.iterrows():
        ax.annotate(r.trace.removesuffix("_trace"), (r.tage, r.gain), textcoords="offset points", xytext=(4, 4))
    ax.axhline(0, c="gray", lw=.8)
    ax.set(xlabel="TAGE-SC-L MPKI (program difficulty)", ylabel="gshare - perceptron misprediction (pct points)",
           title=f"Perceptron gain over gshare vs difficulty (<= {budget:g} KB)")
    ax.grid(alpha=.3)
    save(fig, outdir, "difficulty_gain.png")


def theta_effect(sw, outdir, n=512):
    m = mean_over_traces(sw)
    p = m[(m.predictor == "perceptron") & (m.N == n) & m.h.isin([8, 16, 32])]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for h, g in p.groupby("h"):
        g = g.sort_values("theta_mult")
        ax.plot(g.theta_mult, 100 * g.mr, marker="o", label=f"h = {h}")
    ax.set(xlabel="theta multiplier (x paper value 1.93h+14)", ylabel="misprediction rate (%)",
           title=f"The paper's theta is near the sweet spot (N = {n})")
    ax.legend(); ax.grid(alpha=.3)
    save(fig, outdir, "theta_effect.png")


def weight_heatmap(traces, outdir, n_rows=1024, h=32, top=10):
    fig, axes = plt.subplots(1, len(traces), figsize=(6 * len(traces), 4.5), squeeze=False)
    for ax, tr in zip(axes[0], traces):
        pc, taken, idx, n_instr = sim.load_trace(tr)
        _, W = P.run_perceptron(pc, taken, n_rows, h, P.paper_theta(h))
        mask = sim.scored_mask(idx, n_instr)
        u, cnt = np.unique(pc[mask], return_counts=True)
        sel = u[np.argsort(cnt)[::-1][:top]]
        rows = ((sel >> np.uint64(2)) % np.uint64(n_rows)).astype(int)
        im = ax.imshow(np.abs(W[rows, 1:]), aspect="auto", cmap="viridis", extent=(0.5, h + 0.5, top - 0.5, -0.5))
        ax.set(xlabel="history position (1 = most recent branch)", ylabel="branch (most executed first)",
               title=f"{tr.removesuffix('_trace')}: |weight| by history position")
        ax.set_yticks(range(top), [hex(int(p)) for p in sel], fontsize=6)
        fig.colorbar(im, ax=ax, label="|weight|")
    save(fig, outdir, "weight_heatmap.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", default="results/sweep.csv")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--heatmap-traces", nargs="+", default=["int_21_trace", "int_0_trace"])
    ap.add_argument("--no-difficulty", action="store_true", help="skip when TAGE MPKI is unavailable (dev traces)")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    sw = pd.read_csv(a.sweep)
    budget_vs_mr(sw, a.outdir)
    history_vs_mr(sw, a.outdir)
    theta_effect(sw, a.outdir)
    if not a.no_difficulty:
        difficulty_gain(sw, a.outdir)
    weight_heatmap(a.heatmap_traces, a.outdir)


if __name__ == "__main__":
    main()
