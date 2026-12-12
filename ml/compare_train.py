"""Score YAMNet against the alternative audio models with the app's exact recipe:
grouped 5-fold CV (a baby is never in train and test), StandardScaler -> clip +-6 ->
balanced LogisticRegression, trained on clean + 4 phone-like copies per clip.

Columns:
  clean      held-out clean clips (balanced accuracy, chance 20%)
  phone-sim  held-out clips' phone-like copies
  real: bal  Donate-a-Cry real phone recordings (parents' guesses as labels: rough check only)
  top share  how often the single most-picked sound is picked on real phone audio
             (the app's failure: burp, then sleepy, for everything). 20% would be even.
"""
import json
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from labels import LABELS

warnings.filterwarnings("ignore")
d = np.load("features.npz")
a = np.load("features_aug.npz")
c = np.load("features_cmp.npz")
keep = d["rate"][a["rows"]] != 8000  # same exclusion as train_aug.py (duplicated phone clips)
rows = a["rows"][keep]
y, g = d["y"][rows], d["group"][rows]
dac = np.where(d["source"] == "donateacry")[0]
yd = d["y"][dac]

FEATS = {"yamnet (now)": (d["X"], a["Xa"])}
for key in sorted(c.files):
    if key.startswith("X_"):
        FEATS[key[2:]] = (c[key], c["Xa_" + key[2:]])


def make(C):
    return make_pipeline(StandardScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -6, "a_max": 6}),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def run(Xall, Xa_all, C):
    X, Xa, Xd = Xall[rows], Xa_all[keep], Xall[dac]
    K, D = Xa.shape[1], Xa.shape[2]
    pc, pa, ya, Pd = np.empty(len(y), int), [], [], []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make(C).fit(np.concatenate([X[tr], Xa[tr].reshape(-1, D)]), np.concatenate([y[tr], np.repeat(y[tr], K)]))
        pc[te] = m.predict(X[te])
        pa.append(m.predict(Xa[te].reshape(-1, D))); ya.append(np.repeat(y[te], K))
        Pd.append(m.predict_proba(Xd))
    guess = np.mean(Pd, 0).argmax(1)
    share = np.bincount(guess, minlength=5) / len(guess)
    return {"clean": balanced_accuracy_score(y, pc),
            "phone_sim": balanced_accuracy_score(np.concatenate(ya), np.concatenate(pa)),
            "real_bal": balanced_accuracy_score(yd, guess),
            "top_share": float(share.max()), "top_sound": LABELS[int(share.argmax())], "dim": int(D)}


res = {}
print(f"{'features':22s} {'C':>6s} {'dim':>5s} {'clean':>6s} {'phone-sim':>9s} {'real: bal':>9s}  top share")
for name, (X, Xa) in FEATS.items():
    for C in (0.003, 0.01, 0.03):
        r = run(X, Xa, C)
        res[f"{name} C={C}"] = r
        print(f"{name:22s} {C:6.3f} {r['dim']:5d} {r['clean']:6.1%} {r['phone_sim']:9.1%} {r['real_bal']:9.1%}  "
              f"{r['top_share']:.0%} {r['top_sound']}", flush=True)
json.dump(res, open("results_cmp.json", "w"), indent=2)
