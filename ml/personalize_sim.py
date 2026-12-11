"""Simulate on-device personalization (same algorithm as docs/js/personalize.js).

Base model: trained on the collected tier. "Your baby": the Dunstan tier (a new domain).
We give the model k labelled examples per class from it and test on the rest.
"""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

def personalize(W0, b0, Xs, y, lam, steps=300, lr=0.01):
    """Minimise class-balanced cross-entropy + lam/2 * ||(W,b) - (W0,b0)||^2 with Adam."""
    W, b = W0.copy(), b0.copy()
    counts = np.bincount(y, minlength=W.shape[0])
    sw = 1.0 / counts[y]; sw /= sw.sum()
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(W.shape[0])[y]
    for t in range(1, steps + 1):
        z = Xs @ W.T + b; z -= z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        g = (p - Y) * sw[:, None]
        gW = g.T @ Xs + lam * (W - W0); gb = g.sum(0) + lam * (b - b0)
        for P, G, M, V in ((W, gW, mW, vW), (b, gb, mb, vb)):
            M *= 0.9; M += 0.1 * G; V *= 0.999; V += 0.001 * G * G
            P -= lr * (M / (1 - 0.9 ** t)) / (np.sqrt(V / (1 - 0.999 ** t)) + 1e-8)
    return W, b

d = np.load("features.npz"); X, y, s = d["X"], d["y"], d["source"]
col, dun = s == "dbl_collected", s == "dbl_dunstan"
sc = StandardScaler().fit(X[col]); lr0 = LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000).fit(sc.transform(X[col]), y[col])
W0, b0 = lr0.coef_, lr0.intercept_
Xd, yd = sc.transform(X[dun]), y[dun]
pred = lambda W, b, Xs: (Xs @ W.T + b).argmax(1)
print(f"base model on 'new baby': {balanced_accuracy_score(yd, pred(W0, b0, Xd)):.1%}")
rng = np.random.default_rng(0)
for k in (2, 5, 10, 20):
    row = []
    for lam in (0.003, 0.01, 0.03, 0.1):
        accs = []
        for rep in range(10):
            tr = np.concatenate([rng.choice(np.where(yd == c)[0], k, replace=False) for c in range(5)])
            te = np.setdiff1d(np.arange(len(yd)), tr)
            W, b = personalize(W0, b0, Xd[tr], yd[tr], lam)
            accs.append(balanced_accuracy_score(yd[te], pred(W, b, Xd[te])))
        row.append(f"lam {lam}: {np.mean(accs):.1%}")
    print(f"{k:2d} examples per sound ->  " + "   ".join(row))
