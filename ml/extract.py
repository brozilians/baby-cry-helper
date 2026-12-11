"""Turn every labelled .wav under data/ into a YAMNet embedding vector.

A file is used when its parent folder name is in labels.FOLDER_TO_LABEL, so any
dataset laid out as <anything>/<class>/<clip>.wav is picked up automatically.
Output: features.npz with X (clip vectors), y (label index), source, group, path.
"""
import os
import re
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow_hub as hub  # noqa: E402

from labels import FOLDER_TO_LABEL, LABELS  # noqa: E402

SR = 16000  # YAMNet input rate
DATA = "data"


BANDLIMIT = int(os.environ.get("BANDLIMIT", "8000"))  # 0 = keep full bandwidth
OUT = os.environ.get("OUT", "features.npz")


def resample(audio, sr_from, sr_to):
    g = np.gcd(sr_from, sr_to)
    return resample_poly(audio, sr_to // g, sr_from // g).astype(np.float32)


def load_16k_mono(path):
    """Mono, 16 kHz. By default every clip is first squeezed through 8 kHz, so all
    datasets have the same phone-like bandwidth and the model can't tell sources
    (or classes that come mostly from one source) apart by sample rate alone."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if BANDLIMIT and sr > BANDLIMIT:
        audio, sr = resample(audio, sr, BANDLIMIT), BANDLIMIT
    if sr != SR:
        audio = resample(audio, sr, SR)
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.9  # phones record at very different volumes
    if len(audio) < SR:  # YAMNet needs ~1 s
        audio = np.pad(audio, (0, SR - len(audio)))
    return audio


def clip_vector(frame_embeddings):
    """Summarise per-frame (0.48 s hop) embeddings into one vector per clip."""
    e = frame_embeddings
    return np.concatenate([e.mean(0), e.std(0), e.max(0)])


def group_id(source, path):
    """Recordings from the same baby/phone must stay on one side of a CV split."""
    name = os.path.basename(path)
    if source == "donateacry":
        return "dac-" + name[:36].lower()  # leading UUID = uploading device
    m = re.match(r"(\d+)_[MF]_", name)  # InfantCry-DBL tier 2: <infant id>_<gender>_<class>.wav
    return f"{source}-{m.group(1) if m else name}"  # otherwise no id is known: one clip = one group


def main():
    files = []
    for root, _, names in os.walk(DATA):
        label = FOLDER_TO_LABEL.get(os.path.basename(root).lower())
        if label is None:
            continue
        source = os.path.relpath(root, DATA).split(os.sep)[0]
        files += [(os.path.join(root, n), label, source) for n in sorted(names) if n.lower().endswith(".wav")]
    if not files:
        sys.exit("No labelled .wav files found under data/")

    yamnet = hub.load("https://tfhub.dev/google/yamnet/1")
    X, y, src, grp, paths, rates = [], [], [], [], [], []
    for i, (path, label, source) in enumerate(files, 1):
        try:
            _, emb, _ = yamnet(load_16k_mono(path))
        except Exception as exc:  # corrupt file: skip, but say so
            print("skip", path, exc)
            continue
        X.append(clip_vector(emb.numpy()))
        y.append(LABELS.index(label))
        src.append(source)
        grp.append(group_id(source, path))
        paths.append(path)
        rates.append(sf.info(path).samplerate)
        if i % 100 == 0:
            print(f"{i}/{len(files)}")
    np.savez_compressed(OUT, X=np.array(X), y=np.array(y), source=np.array(src),
                        group=np.array(grp), path=np.array(paths), rate=np.array(rates))
    print(f"saved {len(X)} clips to {OUT}")


if __name__ == "__main__":
    main()
