"""Honest experiments across datasets. Score = balanced accuracy (chance = 20% for 5 classes).

Usage: .venv/bin/python evaluate.py [features.npz]
"""
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from labels import LABELS

warnings.filterwarnings("ignore")
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "features.npz")
X, y, src, grp, rate = d["X"], d["y"], d["source"], d["group"], d["rate"]

MODELS = {
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=3, class_weight="balanced")),
}


def report(title, y_true, preds):
    scores = {m: balanced_accuracy_score(y_true, p) for m, p in preds.items()}
    print(f"{title:58s} " + "  ".join(f"{m} {s:5.1%}" for m, s in scores.items()) + f"   (n={len(y_true)})")
    return preds["logreg"]


def train_test(title, tr, te):
    preds = {m: f().fit(X[tr], y[tr]).predict(X[te]) for m, f in MODELS.items()}
    return report(title, y[te], preds)


def grouped_cv(title, mask):
    idx = np.where(mask)[0]
    preds = {m: np.empty(len(idx), int) for m in MODELS}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X[idx], y[idx], grp[idx]):
        for m, f in MODELS.items():
            preds[m][te] = f().fit(X[idx[tr]], y[idx[tr]]).predict(X[idx[te]])
    return report(title, y[idx], preds)


def confusion(y_true, y_pred):
    print("   rows = truth, cols = guess:", LABELS)
    for i, row in enumerate(confusion_matrix(y_true, y_pred, labels=range(5))):
        print(f"   {LABELS[i]:10s} {row}  recall {row[i] / max(row.sum(), 1):.0%}")


dun, col, dac = src == "dbl_dunstan", src == "dbl_collected", src == "donateacry"
dbl = dun | col

print("--- Does the Dunstan teaching material transfer to other babies?")
p = train_test("train Dunstan videos -> test collected babies", dun, col)
confusion(y[col], p)
train_test("train collected babies -> test Dunstan videos", col, dun)

print("\n--- New babies within one source (grouped by infant id)")
p = grouped_cv("collected tier, 5-fold by infant", col)
confusion(y[col], p)
grouped_cv("collected tier, 44.1 kHz clips only (source-confound control)", col & (rate == 44100))
grouped_cv("Dunstan tier, 5-fold (no infant ids: optimistic)", dun)
grouped_cv("both DBL tiers, 5-fold", dbl)

print("\n--- Cross-dataset: train all DBL -> test Donate-a-Cry (parent-labelled)")
train_test("train DBL -> test Donate-a-Cry", dbl, dac)
