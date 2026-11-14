"""Regress misprediction rate on hardware budget and history length (from results/sweep.csv)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import PolynomialFeatures


def design(d, with_tage):
    X = pd.DataFrame(dict(log2N=np.log2(d.N), h=d.h))
    if with_tage == "tage":
        X["tage_mpki"] = d.tage_mpki
    if with_tage == "trace":  # one 0/1 column per trace: each program gets its own baseline level
        for t in sorted(d.trace.unique())[1:]:
            X[t.removesuffix("_trace")] = (d.trace == t).astype(int)
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sweep", default="results/sweep.csv")
    ap.add_argument("--ref", default="data/reference_results_training_set.csv")
    a = ap.parse_args()
    sw = pd.read_csv(a.sweep)
    ref = pd.read_csv(a.ref)
    tage = {r.Run.removesuffix("_trace"): r["50PercMPKI"] for _, r in ref.iterrows()}
    d = sw[(sw.predictor == "perceptron") & (sw.theta_mult == 1)].copy()
    d["tage_mpki"] = d.trace.str.removesuffix("_trace").map(tage)
    d["config"] = d.N.astype(str) + "_" + d.h.astype(str)  # whole configs are held out, so no config is in train and test
    tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=0).split(d, groups=d.config))
    specs = [("linear: log2N + h", 1, None), ("polynomial deg 2: log2N, h", 2, None),
             ("polynomial deg 2 + TAGE MPKI", 2, "tage"), ("polynomial deg 2 + trace dummies", 2, "trace")]
    rows, fits = [], {}
    for name, deg, tg in specs:
        X = design(d, tg)
        pf = PolynomialFeatures(deg, include_bias=False).fit(X.iloc[tr])
        m = LinearRegression().fit(pf.transform(X.iloc[tr]), d.mr.iloc[tr])
        pred = m.predict(pf.transform(X.iloc[te]))
        fits[name] = (pred, d.mr.iloc[te].values)
        rows.append(dict(model=name, r2_train=m.score(pf.transform(X.iloc[tr]), d.mr.iloc[tr]),
                         r2_test=r2_score(d.mr.iloc[te], pred), n_train=len(tr), n_test=len(te),
                         coefficients="; ".join(f"{n}={c:.4g}" for n, c in zip(pf.get_feature_names_out(), m.coef_))))
    out = pd.DataFrame(rows)
    out.to_csv("results/regression.csv", index=False)
    print(out.drop(columns="coefficients").round(3).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (p, y) in fits.items():
        axes[0].scatter(100 * p, 100 * y, s=12, label=name)
        axes[1].scatter(100 * p, 100 * (y - p), s=12, label=name)
    lim = [0, 100 * d.mr.max()]
    axes[0].plot(lim, lim, c="gray", lw=.8)
    axes[0].set(xlabel="predicted misprediction rate (%)", ylabel="actual (%)", title="Held-out configs: predicted vs actual")
    axes[1].axhline(0, c="gray", lw=.8)
    axes[1].set(xlabel="predicted misprediction rate (%)", ylabel="residual (actual - predicted, pct points)",
                title="Residuals show where the straight-line fit breaks")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/regression_residuals.png", dpi=150)


if __name__ == "__main__":
    main()
