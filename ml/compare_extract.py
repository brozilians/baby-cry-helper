"""Clip vectors from the alternative audio models (embedders.py) on exactly the audio YAMNet saw:
  - every clip in features.npz (DBL + Donate-a-Cry real phone recordings), clean
  - the same K=4 phone-like copies per DBL clip as augment.py (same seed, same order)

Writes features_cmp.npz with, per model and summary ("pooled"/"mms"):
  X_<model>_<kind>   [n_clips, D]      rows in features.npz order
  Xa_<model>_<kind>  [n_dbl, K, D]     rows = augment's "rows"
"""
import os
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import augment  # noqa: E402  (its module-level rng, seed 42, makes the phone-like copies)
from embedders import MODELS  # noqa: E402
from extract import clip_vector, load_16k_mono  # noqa: E402


def main():
    d = np.load("features.npz")
    a = np.load("features_aug.npz")
    rows = a["rows"]
    K = a["Xa"].shape[1]
    models = {k: f() for k, f in MODELS.items()}
    out = {}
    def put(key, shape, idx_val):
        if key not in out:
            out[key] = np.zeros(shape, np.float32)
        out[key][idx_val[0]] = idx_val[1]

    # same audio as augment.py: check against its saved YAMNet vectors on the first clips
    import tensorflow_hub as hub
    yam = hub.load("https://tfhub.dev/google/yamnet/1")

    dbl_pos = {int(i): j for j, i in enumerate(rows)}
    t0 = time.time()
    for i in range(len(d["y"])):
        clean = load_16k_mono(str(d["path"][i]))
        copies = [augment.phone_like(clean) for _ in range(K)] if i in dbl_pos else []
        if i in dbl_pos and dbl_pos[i] < 3:
            j = dbl_pos[i]
            diff = max(np.abs(clip_vector(yam(c)[1].numpy()) - a["Xa"][j, k]).max() for k, c in enumerate(copies))
            print(f"check clip {j}: phone-like copies match augment.py (max diff {diff:.2e})", flush=True)
            assert diff < 1e-3, "phone-like audio differs from augment.py"
        for name, m in models.items():
            for kind, v in m(clean).items():
                put(f"X_{name}_{kind}", (len(d["y"]), len(v)), (i, v))
            for k, c in enumerate(copies):
                for kind, v in m(c).items():
                    put(f"Xa_{name}_{kind}", (len(rows), K, len(v)), ((dbl_pos[i], k), v))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(d['y'])}  {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed("features_cmp.npz", **out)
    print("saved features_cmp.npz", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
