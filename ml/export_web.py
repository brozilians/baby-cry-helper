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
import tensorflow_hub as hub  # noqa: E402

from extract import clip_vector, load_16k_mono  # noqa: E402
from labels import LABELS  # noqa: E402

WEB = "../docs"
bundle = joblib.load("model.joblib")
pipe = bundle["model"]
scaler, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
assert list(lr.classes_) == list(range(len(LABELS)))

head = {
    "labels": LABELS,
    "mean": scaler.mean_.round(6).tolist(),
    "scale": scaler.scale_.round(6).tolist(),
    "coef": lr.coef_.round(6).tolist(),
    "intercept": lr.intercept_.round(6).tolist(),
    "trained_on": "InfantCry-DBL (CC BY 4.0), YAMNet embeddings, 8 kHz band-limited",
    "cv_balanced_accuracy": json.load(open("results.json"))["results"]["logistic regression"]["balanced_accuracy"],
}
os.makedirs(f"{WEB}/model", exist_ok=True)
json.dump(head, open(f"{WEB}/model/head.json", "w"), separators=(",", ":"))
print("head.json", os.path.getsize(f"{WEB}/model/head.json") // 1024, "KB")

# Fixtures: a few clips per class at different native sample rates.
yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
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
    _, emb, _ = yamnet(audio)
    vec = clip_vector(emb.numpy())
    probs = pipe.predict_proba(vec[None])[0]
    fixtures.append({
        "path": os.path.relpath(path, "."), "sr": sr, "label": LABELS[int(d["y"][i])],
        "input": mono.round(6).tolist(),
        "audio16k": {"len": len(audio), "sum": float(audio.sum()), "abs_sum": float(np.abs(audio).sum()),
                     "head": audio[:2000:97].round(6).tolist()},
        "frames": int(emb.shape[0]),
        "probs": probs.round(6).tolist(),
    })
os.makedirs("../tests", exist_ok=True)
json.dump(fixtures, open(f"../tests/fixtures.json", "w"))
print("fixtures:", len(fixtures))
