"""How accurate is the model on the *app's* audio path, not just on neatly cut clips?

Each clip gets 1 s of silence before and after (like a real recording), then goes through
the same trimming as docs/js/dsp.js. Every clip is scored by a model that never saw it
(grouped 5-fold, same as train.py). Variants:
  clean    : the dataset clip as-is (what train.py measures)
  phone    : silence added + trimmed (margin 0.15 s), one pass
  phone_m0 : same, margin 0
  phone_tta: phone + average over 4 time shifts (0, 0.12, 0.24, 0.36 s of leading silence)
"""
import os, sys, numpy as np, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); warnings.filterwarnings("ignore")
import tensorflow_hub as hub
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from extract import load_16k_mono, clip_vector

SR = 16000
def trim(a, margin=0.15, frame=400, hop=160, ratio=0.15, max_s=3.5, win_s=3.0):
    n = max(1, (len(a) - frame) // hop + 1)
    rms = np.array([np.sqrt(np.mean(a[f*hop:f*hop+frame].astype(np.float64)**2)) for f in range(n)])
    thr = rms.max() * ratio
    act = np.where(rms >= thr)[0]; first, last = act[0], act[-1]
    m = round(margin * SR / hop); first = max(0, first - m); last = min(n - 1, last + m)
    mf = round(max_s * SR / hop)
    if last - first + 1 > mf:
        w = round(win_s * SR / hop); e = np.convolve(rms[first:last+1]**2, np.ones(w), "valid")
        first = first + int(np.argmax(e)); last = first + w - 1
    return a[first*hop : min(len(a), last*hop + frame)]

def norm_pad(a):
    p = np.abs(a).max(); a = a / p * 0.9 if p > 0 else a
    return np.pad(a, (0, max(0, SR - len(a)))).astype(np.float32)

d = np.load("features.npz"); keep = np.isin(d["source"], ["dbl_dunstan", "dbl_collected"])
X, y, g, paths = d["X"][keep], d["y"][keep], d["group"][keep], d["path"][keep]
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(y), size=int(sys.argv[1]) if len(sys.argv) > 1 else len(y), replace=False))
yam = hub.load("https://tfhub.dev/google/yamnet/1")
emb = lambda a: clip_vector(yam(a)[1].numpy())
make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))
fold_of = np.empty(len(y), int); models = []
for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g)):
    fold_of[te] = k; models.append(make().fit(X[tr], y[tr]))

preds = {k: [] for k in ("clean", "phone", "phone_m0", "phone_tta")}
for j, i in enumerate(idx):
    m = models[fold_of[i]]; base = load_16k_mono(str(paths[i]))  # already band-limited + normalised
    sil = np.zeros(SR, np.float32)
    rec = lambda lead: np.concatenate([np.zeros(int(lead * SR), np.float32), sil, base, sil])
    P = lambda a: m.predict_proba(emb(a)[None])[0]
    preds["clean"].append(P(base))
    preds["phone"].append(P(norm_pad(trim(rec(0)))))
    preds["phone_m0"].append(P(norm_pad(trim(rec(0), margin=0))))
    preds["phone_tta"].append(np.mean([P(norm_pad(np.concatenate([np.zeros(int(s * SR), np.float32), trim(rec(0))]))) for s in (0, 0.12, 0.24, 0.36)], 0))
    if (j + 1) % 100 == 0: print(j + 1, flush=True)
yt = y[idx]
for k, v in preds.items():
    print(f"{k:10s} balanced accuracy {balanced_accuracy_score(yt, np.argmax(v, 1)):.1%}")
