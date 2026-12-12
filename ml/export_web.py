"""Export the trained classifier head for the web app, plus test fixtures that let the
JavaScript port be checked against Python number for number.

Writes:
  ../docs/model/head.json         scaler + logistic-regression weights
  ../tests/fixtures.json         raw clips -> expected 16 kHz audio stats and probabilities
"""
import json
import os

import joblib
import numpy as np
import soundfile as sf

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from extract import clip_vector, load_16k_mono  # noqa: E402
from labels import LABELS  # noqa: E402

WEB = "../docs"
bundle = joblib.load("model.joblib")
FEATURES = bundle.get("features", "yamnet")
pipe = bundle["model"]
scaler, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
assert list(lr.classes_) == list(range(len(LABELS)))

sig = lambda a: [float(f"{v:.7g}") for v in np.asarray(a).ravel()]
head = {
    "labels": LABELS,
    # 7 significant digits, not fixed decimals: some features have a tiny spread and
    # rounding their scale to 6 decimals made it 0 (division by zero in the browser).
    "mean": sig(scaler.mean_),
    "scale": sig(scaler.scale_),
    "coef": [sig(r) for r in lr.coef_],
    "intercept": sig(lr.intercept_),
    "temperature": round(float(bundle.get("temperature", 1.0)), 4),
    "clip": float(bundle.get("clip", 0)),  # standardised features are capped to +-clip (0 = no cap)
    "features": FEATURES,  # the app refuses a head made for another sound model
    "dim": int(scaler.mean_.shape[0]),
    "trained_on": f"InfantCry-DBL (CC BY 4.0), {FEATURES} embeddings, 8 kHz band-limited, "
                  + bundle.get("note", "clean clips only"),
}
os.makedirs(f"{WEB}/model", exist_ok=True)
json.dump(head, open(f"{WEB}/model/head.json", "w"), separators=(",", ":"))
print("head.json", os.path.getsize(f"{WEB}/model/head.json") // 1024, "KB")

# Fixtures: a few clips per class at different native sample rates.
if FEATURES == "yamnet":
    import tensorflow_hub as hub
    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
    embed = lambda audio: (lambda e: (clip_vector(e), e.shape[0]))(yamnet(audio)[1].numpy())
else:
    from embedders import EfficientAT
    eat = EfficientAT(f"{FEATURES}_as")
    embed = lambda audio: (eat(audio)["pooled"], 0)
d = np.load("features.npz")
rng = np.random.default_rng(0)
picks = []
for rate in (44100, 22050, 16000, 8000):
    idx = np.where(d["rate"] == rate)[0]
    picks += list(rng.choice(idx, size=min(4, len(idx)), replace=False))
fixtures = []
for i in picks:
    path = str(d["path"][i])
    raw, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = raw.mean(axis=1)
    audio = load_16k_mono(path)
    vec, frames = embed(audio)
    L = pipe.decision_function(vec[None])[0] / float(bundle.get("temperature", 1.0))
    probs = np.exp(L - L.max()); probs /= probs.sum()
    fixtures.append({
        "path": os.path.relpath(path, "."), "sr": sr, "label": LABELS[int(d["y"][i])],
        "input": mono.round(6).tolist(),
        "audio16k": {"len": len(audio), "sum": float(audio.sum()), "abs_sum": float(np.abs(audio).sum()),
                     "head": audio[:2000:97].round(6).tolist()},
        "frames": int(frames),
        "emb": [float(f"{v:.6g}") for v in vec[:: max(1, len(vec) // 120)]],  # every k-th value, k = len // 120
        "emb_step": max(1, len(vec) // 120),
        "probs": probs.round(6).tolist(),
    })
os.makedirs("../tests", exist_ok=True)
json.dump(fixtures, open(f"../tests/fixtures.json", "w"))
print("fixtures:", len(fixtures))
