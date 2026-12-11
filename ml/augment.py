"""Make the model robust to real phone recordings.

The first version of the app answered "burp" for almost everything on a real phone. On real
phone recordings (Donate-a-Cry) the clean-trained model also guesses burp 47% of the time,
and it is >=94% "sure" for half of them. So the training clips get phone-like copies:
cheap-mic EQ, room echo, background noise at 0-25 dB SNR, occasional clipping, silence
around the cry, and then the app's own trimming and time shift.

Writes features_aug.npz: Xa[n, K, 3072] (K augmented copies per DBL clip, same order as
the DBL rows of features.npz), plus YAMNet's own "baby cry" score per clean clip.
"""
import csv
import os

import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow_hub as hub  # noqa: E402

from extract import clip_vector, load_16k_mono  # noqa: E402
from apptrim import trim  # noqa: E402  (same trimming as the app)

SR = 16000
K = 4
rng = np.random.default_rng(42)


def colored_noise(n, kind):
    w = rng.normal(0, 1, n)
    if kind == "white":
        return w
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1]
    spec = np.fft.rfft(w) / (f ** (0.5 if kind == "pink" else 1.0))
    return np.fft.irfft(spec, n)


def phone_like(a):
    a = a.astype(np.float64)
    # cheap microphone: high-pass, random presence peak/dip, gentle low-pass
    sos = butter(2, rng.uniform(80, 400), "highpass", fs=SR, output="sos")
    a = sosfilt(sos, a)
    if rng.random() < 0.7:
        lo = rng.uniform(400, 2500)
        band = sosfilt(butter(2, [lo, min(lo * 1.6, 3900)], "bandpass", fs=SR, output="sos"), a)
        a = a + rng.uniform(-0.5, 1.0) * band
    if rng.random() < 0.5:
        a = sosfilt(butter(4, rng.uniform(2500, 3900), "lowpass", fs=SR, output="sos"), a)
    # room echo
    if rng.random() < 0.7:
        rt60 = rng.uniform(0.15, 0.7)
        t = np.arange(int(rt60 * SR)) / SR
        ir = rng.normal(0, 1, len(t)) * np.exp(-6.9 * t / rt60)
        ir[0] = 1.0
        wet = fftconvolve(a, ir)[: len(a)]
        a = a + rng.uniform(0.1, 0.6) * wet / (np.abs(wet).max() + 1e-9) * np.abs(a).max()
    # silence around the cry, as in a real recording
    pre, post = rng.uniform(0.2, 1.5), rng.uniform(0.2, 1.5)
    a = np.concatenate([np.zeros(int(pre * SR)), a, np.zeros(int(post * SR))])
    # background noise
    kind = rng.choice(["white", "pink", "brown", "hum"])
    if kind == "hum":
        tt = np.arange(len(a)) / SR
        noise = np.sin(2 * np.pi * rng.choice([50, 60]) * tt) + 0.3 * colored_noise(len(a), "pink")
    else:
        noise = colored_noise(len(a), kind)
    snr = rng.uniform(0, 25)
    sig_p = np.mean(a[a != 0] ** 2) if np.any(a) else 1e-9
    noise *= np.sqrt(sig_p / (np.mean(noise ** 2) * 10 ** (snr / 10)))
    a = a + noise
    if rng.random() < 0.1:  # overdriven mic
        a = np.clip(a, -0.5 * np.abs(a).max(), 0.5 * np.abs(a).max())
    a = trim(a.astype(np.float32))
    a = np.concatenate([np.zeros(int(rng.choice([0, 0.12, 0.24, 0.36]) * SR), np.float32), a])
    a = a / (np.abs(a).max() + 1e-9) * 0.9
    return np.pad(a, (0, max(0, SR - len(a)))).astype(np.float32)


def main():
    d = np.load("features.npz")
    dbl = np.where(np.isin(d["source"], ["dbl_dunstan", "dbl_collected"]))[0]
    yam = hub.load("https://tfhub.dev/google/yamnet/1")
    names = [r["display_name"] for r in csv.DictReader(open(yam.class_map_path().numpy().decode()))]
    baby = [i for i, n in enumerate(names) if n in ("Baby cry, infant cry", "Crying, sobbing", "Whimper", "Baby laughter")]
    Xa = np.zeros((len(dbl), K, 3072), np.float32)
    cry_score = np.zeros(len(dbl), np.float32)
    for j, i in enumerate(dbl):
        clean = load_16k_mono(str(d["path"][i]))
        sc, _, _ = yam(clean)
        cry_score[j] = sc.numpy()[:, baby].max(1).mean()
        for k in range(K):
            Xa[j, k] = clip_vector(yam(phone_like(clean))[1].numpy())
        if (j + 1) % 100 == 0:
            print(j + 1, flush=True)
    np.savez_compressed("features_aug.npz", Xa=Xa, rows=dbl, cry_score=cry_score, baby_classes=np.array(baby))
    print("saved features_aug.npz", Xa.shape)


if __name__ == "__main__":
    main()
