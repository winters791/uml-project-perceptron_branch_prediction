"""Linear-separability case study from results/offline.csv -> results/separability*.csv, figures/separability.png.

Looks for branches where linear models plateau but non-linear ones do clearly better,
then finds the few history bits that matter and prints their truth table.
"""
import argparse
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, export_text

import offline as O
import sim

NONLINEAR = ["kNN", "SVC (RBF)", "DecisionTree", "RandomForest", "AdaBoost", "XGBoost", "MLP"]


def gaps(df):
    acc = df.pivot_table(index=["trace", "pc"], columns="model", values="accuracy")
    g = pd.DataFrame(dict(linear_best=acc[O.LINEAR].max(axis=1), nonlinear_best=acc[NONLINEAR].max(axis=1),
                          majority=acc["Majority class"]))
    g["gap"] = g.nonlinear_best - g.linear_best
    return g.reset_index().sort_values("gap", ascending=False)


def key_bits(X, y, k=3):
    """Indices (0 = most recent branch) of the k history bits a random forest finds most useful."""
    rf = RandomForestClassifier(200, max_depth=8, n_jobs=2, random_state=0).fit(X, y)
    return sorted(np.argsort(rf.feature_importances_)[::-1][:k])


def truth_table(X, y, bits):
    rows = []
    for combo in itertools.product([0, 1], repeat=len(bits)):
        m = (X[:, bits] == np.array(combo)).all(axis=1)
        rows.append(dict(**{f"bit{b + 1}": c for b, c in zip(bits, combo)}, n=int(m.sum()),
                         taken_rate=float(y[m].mean()) if m.any() else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", default="results/offline.csv")
    a = ap.parse_args()
    g = gaps(pd.read_csv(a.offline))
    g.to_csv("results/separability.csv", index=False)
    top = g.iloc[0]
    pc, taken, _, _ = sim.load_trace(top.trace)
    d = O.build_dataset(pc, taken, np.uint64(int(top.pc, 16)))
    bits = key_bits(d["Xtr"], d["ytr"])
    tt = truth_table(d["Xtr"], d["ytr"], bits)
    tt.to_csv("results/separability_table.csv", index=False)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0).fit(d["Xtr"], d["ytr"])
    print(f"top gap branch: {top.trace} {top.pc}  linear={top.linear_best:.3f} nonlinear={top.nonlinear_best:.3f}")
    print(f"key history bits (1 = most recent): {[b + 1 for b in bits]}\n{tt.round(3).to_string(index=False)}")
    print(export_text(tree, feature_names=[f"bit{i + 1}" for i in range(O.H)]))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    a1.scatter(g.linear_best, g.nonlinear_best, s=25)
    a1.plot([0, 1], [0, 1], c="gray", lw=.8)
    lo = min(g.linear_best.min(), g.nonlinear_best.min()) - .02
    a1.set(xlim=(lo, 1.01), ylim=(lo, 1.01), xlabel="best linear model accuracy", ylabel="best non-linear model accuracy",
           title="Most branches: no gap; a few: non-linear wins")
    a1.annotate("largest gap", (top.linear_best, top.nonlinear_best), textcoords="offset points", xytext=(-60, -4))
    pivot = tt.pivot_table(index=[f"bit{bits[0] + 1}", f"bit{bits[1] + 1}"], columns=f"bit{bits[2] + 1}", values="taken_rate")
    im = a2.imshow(pivot.values, vmin=0, vmax=1, cmap="coolwarm", aspect="auto")
    a2.set_xticks(range(2), [f"bit{bits[2] + 1} = {v}" for v in pivot.columns])
    a2.set_yticks(range(len(pivot)), [f"{i[0]},{i[1]}" for i in pivot.index])
    a2.set(ylabel=f"bit{bits[0] + 1}, bit{bits[1] + 1}", title="Taken rate by the 3 key history bits")
    for (i, j), v in np.ndenumerate(pivot.values):
        a2.text(j, i, f"{v:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=a2, label="taken rate")
    fig.tight_layout()
    fig.savefig("figures/separability.png", dpi=150)


if __name__ == "__main__":
    main()
