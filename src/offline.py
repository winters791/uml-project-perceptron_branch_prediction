"""Offline ML on the hardest static branches -> results/offline.csv.

Each execution of a chosen branch is one row: features are the last h global
outcomes just before it (0/1, column 0 = most recent), label is taken. Rows are
split in time order (first 70% train, last 30% test) because a random split
would let the model train on the future of the very history it is tested on.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import predictors as P
import sim

H = 32
TRAIN_CAP, SLOW_CAP, TEST_CAP = 30_000, 10_000, 30_000  # most recent rows kept; SVC/kNN are slow on big sets
LINEAR = ["Perceptron (online)", "LogisticRegression", "LinearSVC"]


def history_features(taken, positions, h=H):
    """Row r holds the h outcomes before stream position positions[r], newest first."""
    padded = np.concatenate([np.zeros(h, np.uint8), taken])
    return padded[positions[:, None] - 1 - np.arange(h)[None, :] + h]


def build_dataset(pc, taken, target_pc, h=H):
    """Time-ordered split for one static branch. Returns positions and features/labels per split."""
    pos = np.flatnonzero(pc == target_pc)
    cut = int(0.7 * len(pos))
    tr, te = pos[:cut][-TRAIN_CAP:], pos[cut:][-TEST_CAP:]
    return dict(tr_pos=tr, te_pos=te, Xtr=history_features(taken, tr, h), ytr=taken[tr],
                Xte=history_features(taken, te, h), yte=taken[te])


def models():
    """(name, estimator, row cap, param grid or None). Tuned ones use GridSearchCV with TimeSeriesSplit."""
    cv = TimeSeriesSplit(5)
    tuned = lambda est, grid: GridSearchCV(est, grid, cv=cv, scoring="f1", n_jobs=1)
    return [
        ("Majority class", DummyClassifier(strategy="most_frequent"), TRAIN_CAP),
        ("LogisticRegression", tuned(LogisticRegression(max_iter=500), {"C": [0.01, 0.1, 1, 10]}), TRAIN_CAP),
        ("BernoulliNB", BernoulliNB(), TRAIN_CAP),
        ("kNN", tuned(KNeighborsClassifier(), {"n_neighbors": [5, 15, 51]}), SLOW_CAP),
        ("LinearSVC", LinearSVC(dual="auto", max_iter=5000, random_state=0), TRAIN_CAP),
        ("SVC (RBF)", SVC(kernel="rbf", random_state=0), SLOW_CAP),
        ("DecisionTree", tuned(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 4, 8, 16]}), TRAIN_CAP),
        ("RandomForest", RandomForestClassifier(100, n_jobs=2, random_state=0), TRAIN_CAP),
        ("AdaBoost", AdaBoostClassifier(n_estimators=100, random_state=0), TRAIN_CAP),
        ("XGBoost", XGBClassifier(n_estimators=200, max_depth=4, n_jobs=2, random_state=0, verbosity=0), TRAIN_CAP),
        ("MLP", MLPClassifier((64, 32), max_iter=200, random_state=0), TRAIN_CAP),
    ]


def score_row(base, name, y, p, params=""):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(**base, model=name, accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                tn=tn, fp=fp, fn=fn, tp=tp, best_params=params)


def hardest_branches(traces, n_rows, h, k):
    """Top-k static branches by mispredictions of the online perceptron (scored window), pooled over traces."""
    data, cand = {}, []
    for tr in traces:
        pc, taken, idx, n_instr = sim.load_trace(tr)
        pred = P.run_perceptron(pc, taken, n_rows, h, P.paper_theta(h))[0]
        st = sim.per_branch_stats(pc, taken, pred, sim.scored_mask(idx, n_instr))
        st["trace"] = tr
        cand.append(st)
        data[tr] = (pc, taken, pred)
    c = pd.concat(cand).sort_values("misses", ascending=False).head(k).reset_index(drop=True)
    return c, data


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("-k", type=int, default=20, help="number of hardest branches")
    ap.add_argument("--rows", type=int, default=1024, help="perceptron table rows for ranking branches")
    ap.add_argument("--h", type=int, default=32, help="perceptron history length for ranking branches")
    ap.add_argument("-o", "--out", default="results/offline.csv")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    hard, data = hardest_branches(a.traces, a.rows, a.h, a.k)
    hard.to_csv(a.out.replace(".csv", "_branches.csv"), index=False)
    out = []
    for rank, b in hard.iterrows():
        pc, taken, pred = data[b.trace]
        d = build_dataset(pc, taken, b.pc)
        base = dict(trace=b.trace, pc=hex(int(b.pc)), rank=rank, n_train=len(d["ytr"]), n_test=len(d["yte"]),
                    test_taken_rate=d["yte"].mean())
        out.append(score_row(base, "Perceptron (online)", d["yte"], pred[d["te_pos"]]))
        for name, est, cap in models():
            est.fit(d["Xtr"][-cap:], d["ytr"][-cap:])
            params = str(est.best_params_) if isinstance(est, GridSearchCV) else ""
            out.append(score_row(base, name, d["yte"], est.predict(d["Xte"]), params))
        print(f"branch {rank + 1}/{len(hard)} {b.trace} {hex(int(b.pc))}: "
              + ", ".join(f"{r['model'][:6]}={r['accuracy']:.2f}" for r in out[-12:]), flush=True)
        pd.DataFrame(out).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
