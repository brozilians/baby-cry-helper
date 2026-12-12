"""Compare the clean-trained model with one trained on clean + phone-like copies, then
calibrate its confidence and export the better one for the app.

Grouped 5-fold CV (a baby is never in both train and test). Test sets:
  clean      held-out dataset clips
  phone-sim  held-out clips' phone-like copies (augment.py)
  real phone Donate-a-Cry: 457 real phone-app recordings. Its labels are parents' guesses,
             so the score there is only a rough check; the "burp share" shows the bias
             that broke the first app version.

Usage: .venv/bin/python train_aug.py [--export]
       FEATURES=mn10 .venv/bin/python train_aug.py [--export]   (EfficientAT mn10, see compare_train.py)
"""
import os
import json
import sys
import warnings

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from labels import LABELS

warnings.filterwarnings("ignore")
FEATURES = os.environ.get("FEATURES", "yamnet")
d = dict(np.load("features.npz"))
a = dict(np.load("features_aug.npz"))
if FEATURES != "yamnet":  # same clips and phone-like copies, other sound model (compare_extract.py)
    c = np.load("features_cmp.npz")
    d["X"], a["Xa"] = c[f"X_{FEATURES}_pooled"], c[f"Xa_{FEATURES}_pooled"]
rows = a["rows"]
# The 20 clips at 8 kHz in InfantCry-DBL are exact copies of Donate-a-Cry phone recordings
# (YAMNet embedding distance 0.0), all filed as "eh"/burp. They taught the model
# "phone recording = burp", which is what broke the first app version. Leave them out.
keep = d["rate"][rows] != 8000
rows = rows[keep]
X, y, g = d["X"][rows], d["y"][rows], d["group"][rows]
Xa = a["Xa"][keep]  # [n, K, 3072]
K = Xa.shape[1]
dac = d["source"] == "donateacry"
Xd, yd = d["X"][dac], d["y"][dac]
BURP = LABELS.index("burp")

CLIP = 6.0  # cap standardised features: on real phone recordings some reached 300 and one
            # feature alone could swing an answer to "100% sure"
make = lambda C: make_pipeline(StandardScaler(), FunctionTransformer(np.clip, kw_args={"a_min": -CLIP, "a_max": CLIP}),
                               LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def logits(m, Z):
    return m.decision_function(Z)


def softmax(L, T=1.0):
    L = L / T
    L = L - L.max(1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(1, keepdims=True)


def run(use_aug, C):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    pc, pa, la, ya_all = np.empty(len(y), int), [], [], []
    dac_P = []
    for tr, te in cv.split(X, y, g):
        Xtr, ytr = X[tr], y[tr]
        if use_aug:
            Xtr = np.concatenate([Xtr, Xa[tr].reshape(-1, Xa.shape[2])])
            ytr = np.concatenate([ytr, np.repeat(y[tr], K)])
        m = make(C).fit(Xtr, ytr)
        pc[te] = m.predict(X[te])
        L = logits(m, Xa[te].reshape(-1, Xa.shape[2]))
        la.append(L)
        ya_all.append(np.repeat(y[te], K))
        dac_P.append(softmax(logits(m, Xd)))
    La, Ya = np.concatenate(la), np.concatenate(ya_all)
    Pd = np.mean(dac_P, 0)
    return {
        "clean": balanced_accuracy_score(y, pc),
        "phone_sim": balanced_accuracy_score(Ya, La.argmax(1)),
        "real_phone_bal": balanced_accuracy_score(yd, Pd.argmax(1)),
        "real_phone_burp_share": float((Pd.argmax(1) == BURP).mean()),
        "real_phone_median_conf": float(np.median(Pd.max(1))),
        "_La": La, "_Ya": Ya,
    }


results = {}
CONFIGS = ((("clean-trained", False, 0.05), ("clean+phone-like", True, 0.05), ("clean+phone-like, C=0.01", True, 0.01))
           if FEATURES == "yamnet" else
           (("clean-trained", False, 0.03), ("clean+phone-like, C=0.01", True, 0.01), ("clean+phone-like, C=0.03", True, 0.03)))
for name, use_aug, C in CONFIGS:
    r = run(use_aug, C)
    r["C"] = C
    results[name] = r
    print(f"{name:26s} clean {r['clean']:.1%} | phone-sim {r['phone_sim']:.1%} | real phone: bal {r['real_phone_bal']:.1%}, "
          f"burp {r['real_phone_burp_share']:.0%} of guesses, median confidence {r['real_phone_median_conf']:.2f}")

best = max((n for n in results if n != "clean-trained"), key=lambda n: results[n]["phone_sim"])
r = results[best]
# Temperature scaling on held-out phone-sim predictions: makes "90% sure" mean ~90% right.
nll = lambda T: -np.mean(np.log(softmax(r["_La"], T)[np.arange(len(r["_Ya"])), r["_Ya"]] + 1e-12))
T = float(minimize_scalar(nll, bounds=(0.3, 20), method="bounded").x)
P = softmax(r["_La"], T)
conf, ok = P.max(1), P.argmax(1) == r["_Ya"]
print(f"\nbest: {best}; temperature {T:.2f}")
for lo, hi in ((0, 0.35), (0.35, 0.55), (0.55, 0.8), (0.8, 1.01)):
    m = (conf >= lo) & (conf < hi)
    if m.any():
        print(f"   shown confidence {lo:.0%}-{min(hi, 1):.0%}: right {ok[m].mean():.0%} of the time ({m.mean():.0%} of answers)")

out = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
out["best"], out["temperature"], out["features"] = best, T, FEATURES
json.dump(out, open("results_aug.json" if FEATURES == "yamnet" else f"results_aug_{FEATURES}.json", "w"), indent=2)

if "--export" in sys.argv:
    C = results[best]["C"]
    Xall = np.concatenate([X, Xa.reshape(-1, Xa.shape[2])])
    yall = np.concatenate([y, np.repeat(y, K)])
    joblib.dump({"model": make(C).fit(Xall, yall), "labels": LABELS, "temperature": T, "clip": CLIP,
                 "features": FEATURES,
                 "note": f"trained on clean + {K} phone-like copies per clip ({best})"}, "model.joblib")
    print("saved model.joblib (clean + phone-like), temperature", round(T, 2))
