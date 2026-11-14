"""Cluster static branches by behaviour (Ward hierarchical + DBSCAN) -> results/cluster_*.csv, figures/cluster_*.png."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import predictors as P
import sim

FEATURES = ["taken_rate", "flip_rate", "log_execs", "mr_bimodal", "mr_gshare", "mr_perceptron", "gain_vs_bimodal"]
MIN_PTS = 5


def branch_table(traces, min_execs, budget_kb=4.0):
    """One row per static branch (>= min_execs scored executions) pooled over traces."""
    cfg = sim.default_configs(budget_kb)
    parts = []
    for tr in traces:
        pc, taken, idx, n_instr = sim.load_trace(tr)
        mask = sim.scored_mask(idx, n_instr)
        base = None
        for kind in ("bimodal", "gshare", "perceptron"):
            st = sim.per_branch_stats(pc, taken, sim.run_predictor(kind, pc, taken, **cfg[kind]), mask)
            st[f"mr_{kind}"] = st.misses / st.execs
            base = st.drop(columns="misses") if base is None else base.merge(st[["pc", f"mr_{kind}"]], on="pc")
        base["trace"] = tr.removesuffix("_trace")
        parts.append(base)
    d = pd.concat(parts)
    d = d[d.execs >= min_execs].reset_index(drop=True)
    d["log_execs"] = np.log10(d.execs)
    d["gain_vs_bimodal"] = d.mr_bimodal - d.mr_perceptron
    return d


def knee(y):
    """Point of a sorted curve furthest from the straight line joining its ends (a simple elbow finder)."""
    x = np.arange(len(y))
    line = y[0] + (y[-1] - y[0]) * x / (len(y) - 1)
    return int(np.argmax(line - y)) if y[-1] > y[0] else int(np.argmax(y - line))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--min-execs", type=int, default=1000)
    ap.add_argument("--outdir", default="figures")
    a = ap.parse_args()
    d = branch_table(a.traces, a.min_execs)
    Z = StandardScaler().fit_transform(d[FEATURES])
    print(f"{len(d)} static branches with >= {a.min_execs} executions")

    link = linkage(Z, "ward")
    sil = {k: silhouette_score(Z, fcluster(link, k, "maxclust")) for k in range(2, 9)}
    k_best = max(sil, key=sil.get)
    d["ward"] = fcluster(link, k_best, "maxclust")

    kd = np.sort(NearestNeighbors(n_neighbors=MIN_PTS).fit(Z).kneighbors(Z)[0][:, -1])
    eps = float(kd[knee(kd)])
    d["dbscan"] = DBSCAN(eps=eps, min_samples=MIN_PTS).fit_predict(Z)
    core = d.dbscan >= 0
    n_db = d.loc[core, "dbscan"].nunique()
    sil_db = silhouette_score(Z[core], d.dbscan[core]) if n_db > 1 else float("nan")
    summary = pd.DataFrame([dict(method="ward", k=k_best, silhouette=sil[k_best], noise=0, eps=np.nan),
                            dict(method="dbscan", k=n_db, silhouette=sil_db, noise=int((~core).sum()), eps=eps)])
    print(summary.round(3).to_string(index=False), "\nward silhouette by k:", {k: round(v, 3) for k, v in sil.items()})

    d.to_csv("results/cluster_branches.csv", index=False)
    summary.to_csv("results/cluster_summary.csv", index=False)
    for col in ("ward", "dbscan"):
        d.groupby(col)[FEATURES + ["execs"]].mean().assign(n=d.groupby(col).size()).to_csv(f"results/cluster_centroids_{col}.csv")
        pd.crosstab(d[col], d.trace).to_csv(f"results/cluster_by_trace_{col}.csv")

    os.makedirs(a.outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    dendrogram(link, truncate_mode="lastp", p=30, ax=ax, no_labels=True, color_threshold=0)
    cut = link[-(k_best - 1), 2]
    ax.axhline(cut, c="r", ls="--", label=f"cut -> k = {k_best}")
    ax.set(ylabel="Ward merge distance", xlabel="branches (last 30 merged groups)", title="Ward dendrogram: cut chosen by silhouette")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{a.outdir}/cluster_dendrogram.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(kd); ax.axhline(eps, c="r", ls="--", label=f"eps = {eps:.2f}")
    ax.set(xlabel="branches sorted by distance", ylabel=f"distance to {MIN_PTS}th neighbour", title="DBSCAN eps from the k-distance elbow")
    ax.legend(); fig.tight_layout(); fig.savefig(f"{a.outdir}/cluster_kdistance.png", dpi=150); plt.close(fig)

    xy = PCA(2, random_state=0).fit_transform(Z)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, title in zip(axes, ("ward", "dbscan", "trace"), (f"Ward (k={k_best}, sil={sil[k_best]:.2f})",
                                                                   f"DBSCAN (noise = grey, sil={sil_db:.2f})", "Same branches coloured by trace")):
        for lab, g in d.groupby(col):
            ax.scatter(xy[g.index, 0], xy[g.index, 1], s=12, label=str(lab), c="lightgray" if lab == -1 else None)
        ax.set(xlabel="PC 1", ylabel="PC 2", title=title); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{a.outdir}/cluster_pca.png", dpi=150)


if __name__ == "__main__":
    main()
