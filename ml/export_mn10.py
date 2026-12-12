"""Export EfficientAT mn10 for the web app.

The app does the audio front end itself (docs/js/mel.js, mirrored by `logmel` below):
  16 kHz audio -> resample_poly x2 -> 32 kHz -> preemphasis -> STFT (n_fft 1024, hann 800, hop 320)
  -> power -> 128 mel bands (matrix exported here) -> log(x + 1e-5) -> (x + 4.5) / 5
The network (mel [1, 1, 128, T] -> 960-d pooled embedding) runs in ONNX Runtime Web.

Writes ../docs/model/mn10/mn10.onnx and ../docs/model/mn10/mel.json, and checks:
  1. numpy front end == EfficientAT's torch front end
  2. ONNX Runtime == PyTorch
  3. the whole path == the features the classifier was trained on (features_cmp.npz)
"""
import json
import os

import numpy as np
import onnxruntime as ort
import torch
from scipy.signal import resample_poly

from embedders import EfficientAT
from extract import load_16k_mono

OUT = os.path.join("..", "docs", "model", "mn10")
N_FFT, WIN, HOP = 1024, 800, 320


def mel_matrix(eat):
    import torchaudio
    m, _ = torchaudio.compliance.kaldi.get_mel_banks(128, N_FFT, 32000, eat.mel.fmin, eat.mel.fmax,
                                                     vtln_low=100.0, vtln_high=-500.0, vtln_warp_factor=1.0)
    return torch.nn.functional.pad(m, (0, 1)).numpy().astype(np.float64)  # [128, 513]


def window():
    n = np.arange(WIN)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))  # torch.hann_window(800, periodic=False)
    full = np.zeros(N_FFT)
    left = (N_FFT - WIN) // 2  # torch.stft centres a shorter window inside n_fft
    full[left:left + WIN] = w
    return full


def logmel(wav16, M):
    x = resample_poly(wav16.astype(np.float64), 2, 1)
    x = x[1:] - 0.97 * x[:-1]  # preemphasis (conv1d with [-0.97, 1])
    x = np.pad(x, N_FFT // 2, mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    frames = np.stack([x[i * HOP:i * HOP + N_FFT] for i in range(n)]) * window()
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # [T, 513]
    mel = M @ power.T  # [128, T]
    return ((np.log(mel + 1e-5) + 4.5) / 5).astype(np.float32)


class Net(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features

    def forward(self, x):
        for layer in self.features:
            x = layer(x)
        return torch.nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)


def main():
    os.makedirs(OUT, exist_ok=True)
    eat = EfficientAT("mn10_as")
    M = mel_matrix(eat)
    net = Net(eat.model).eval()

    path = os.path.join(OUT, "mn10.onnx")
    dummy = torch.zeros(1, 1, 128, 300)
    torch.onnx.export(net, dummy, path, input_names=["mel"], output_names=["embedding"],
                      dynamic_axes={"mel": {3: "frames"}}, opset_version=17, do_constant_folding=True)
    print("saved", path, round(os.path.getsize(path) / 1e6, 1), "MB")

    # mel matrix, stored sparsely: per band, first non-zero bin and the weights from there
    rows = []
    for r in M:
        nz = np.nonzero(r)[0]
        rows.append({"start": int(nz[0]), "w": [float(f"{v:.8g}") for v in r[nz[0]:nz[-1] + 1]]})
    json.dump({"n_fft": N_FFT, "win": WIN, "hop": HOP, "bins": int(M.shape[1]), "bands": rows},
              open(os.path.join(OUT, "mel.json"), "w"), separators=(",", ":"))

    sess = ort.InferenceSession(path)
    d = np.load("features.npz")
    cmp = np.load("features_cmp.npz")
    worst = {"front": 0, "onnx": 0, "full": 0}
    for i in (0, 40, 400, 900, 1600, 1900):
        w = load_16k_mono(str(d["path"][i]))
        with torch.no_grad():
            ref_mel = eat.mel(torch.from_numpy(resample_poly(w, 2, 1).astype(np.float32))[None])[0].numpy()
            mel = logmel(w, M)
            ref_emb = net(torch.from_numpy(mel)[None, None]).numpy()[0]
        emb = sess.run(None, {"mel": mel[None, None]})[0][0]
        worst["front"] = max(worst["front"], np.abs(mel - ref_mel).max())
        worst["onnx"] = max(worst["onnx"], np.abs(emb - ref_emb).max())
        worst["full"] = max(worst["full"], np.abs(emb - cmp["X_mn10_pooled"][i]).max() / (np.abs(cmp["X_mn10_pooled"][i]).max()))
    print(f"numpy front end vs torch: max diff {worst['front']:.2e}")
    print(f"ONNX Runtime vs PyTorch:  max diff {worst['onnx']:.2e}")
    print(f"whole path vs training features: max rel diff {worst['full']:.2e}")
    assert worst["front"] < 1e-3 and worst["onnx"] < 1e-3 and worst["full"] < 1e-2


if __name__ == "__main__":
    main()
