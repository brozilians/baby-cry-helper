"""Evaluate classifiers on the YAMNet clip vectors, honestly.

- Cross-validation keeps every baby/device in only one fold (StratifiedGroupKFold),
  so the score reflects a *new* baby, which is what the app will face.
- Balanced accuracy is the headline number: with lopsided classes, always
  answering the most common one gets high plain accuracy and is useless.
"""
import json
import os
import warnings

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from labels import LABELS

warnings.filterwarnings("ignore")

d = np.load("features.npz")
X, y, groups, source = d["X"], d["y"], d["group"], d["source"]
# Donate-a-Cry labels are parents' guesses and don't match the Dunstan sounds (see README),
# so it's left out unless asked for. SOURCES=donateacry,dbl_dunstan,... to choose.
keep = os.environ.get("SOURCES", "dbl_dunstan,dbl_collected").split(",")
m = np.isin(source, keep)
X, y, groups, source = X[m], y[m], groups[m], source[m]
present = sorted(set(y))
names = [LABELS[i] for i in present]

MODELS = {
    "always most common (baseline)": lambda: DummyClassifier(strategy="most_frequent"),
    "logistic regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)),
    "SVM (RBF)": lambda: make_pipeline(
        StandardScaler(), SVC(C=3, class_weight="balanced", probability=True)),
}

print(f"{len(y)} clips, {len(set(groups))} babies/devices, sources: {sorted(set(source))}")
print("per class:", {LABELS[i]: int((y == i).sum()) for i in present}, "\n")

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
results = {}
for name, make in MODELS.items():
    pred = np.empty_like(y)
    for tr, te in cv.split(X, y, groups):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    bacc, acc = balanced_accuracy_score(y, pred), accuracy_score(y, pred)
    cm = confusion_matrix(y, pred, labels=present)
    recall = cm.diagonal() / cm.sum(1)
    results[name] = {"balanced_accuracy": round(bacc, 3), "accuracy": round(acc, 3),
                     "recall": {n: round(r, 3) for n, r in zip(names, recall)},
                     "confusion": cm.tolist()}
    print(f"== {name}\n   balanced accuracy {bacc:.1%}   plain accuracy {acc:.1%}")
    print("   recall per class: " + ", ".join(f"{n} {r:.0%}" for n, r in zip(names, recall)))

best = max((n for n in MODELS if "baseline" not in n), key=lambda n: results[n]["balanced_accuracy"])
print(f"\nchance level for {len(present)} classes: {1/len(present):.0%} balanced accuracy")
print(f"best: {best}\nconfusion (rows = truth, cols = guess), order {names}:")
for n, row in zip(names, results[best]["confusion"]):
    print(f"   {n:10s} {row}")

joblib.dump({"model": MODELS[best]().fit(X, y), "labels": LABELS}, "model.joblib")
json.dump({"best": best, "results": results, "clips": len(y)}, open("results.json", "w"), indent=2)
print("\nsaved model.joblib and results.json")
