"""Alternative audio models to compare with YAMNet (PyTorch, CPU).

Each embedder takes a 16 kHz mono float32 waveform (the same audio YAMNet gets) and returns
a dict of clip vectors:
  "pooled": the model's own clip embedding
  "mms":    mean + std + max over time of the last feature map (same summary as YAMNet's)

Model code lives in .ext/ (git clones of EfficientAT and PANNs), weights in .ext/weights/.
Weights are loaded with weights_only=True so the files cannot run code.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(HERE, ".ext")
W = os.path.join(EXT, "weights")
torch.set_num_threads(os.cpu_count() or 4)


class _SafePickle:
    """The CNN14 file (old torch format) also stores one numpy array, which weights_only
    rejects. A scan of the file shows exactly these classes; nothing else may load."""
    import pickle as _p
    ALLOWED = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"),
               ("torch", "FloatStorage"), ("torch", "LongStorage"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("_codecs", "encode")}

    class Unpickler(_p.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in _SafePickle.ALLOWED:
                raise _SafePickle._p.UnpicklingError(f"blocked {module}.{name}")
            return super().find_class(module, name)

    @staticmethod
    def load(f, **kw):
        return _SafePickle.Unpickler(f, **kw).load()


def _mms(t):  # t: [C, T]
    t = t.numpy()
    return np.concatenate([t.mean(1), t.std(1), t.max(1)]).astype(np.float32)


class EfficientAT:
    """MobileNetV3 trained on AudioSet (Schmid et al.). mn10 ~ 4.9M params, mn04 ~ 1M."""

    def __init__(self, name="mn10_as"):
        repo = os.path.join(EXT, "EfficientAT")
        sys.path.insert(0, repo)
        cwd = os.getcwd(); os.chdir(repo)  # its helpers read metadata/ relative to the repo
        try:
            from models.mn.model import get_model
            from models.preprocess import AugmentMelSTFT
            from helpers.utils import NAME_TO_WIDTH
        finally:
            os.chdir(cwd)
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):  # get_model prints the whole network
            self.model = get_model(width_mult=NAME_TO_WIDTH(name), pretrained_name=None, head_type="mlp")
            self.mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320)
        sd = torch.load(os.path.join(W, name.split("_")[0] + "_as.pt"), map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd)
        self.model.eval(); self.mel.eval()
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, wav16):
        wav = torch.from_numpy(resample_poly(wav16, 2, 1).astype(np.float32))[None]
        x = self.mel(wav).unsqueeze(0)  # [1, 1, 128, T]
        for layer in self.model.features:
            x = layer(x)
        pooled = F.adaptive_avg_pool2d(x, 1).flatten()
        return {"pooled": pooled.numpy().astype(np.float32), "mms": _mms(x[0].mean(1))}


class Cnn14:
    """PANNs CNN14, the 16 kHz version (Kong et al.). ~80M params."""

    def __init__(self):
        import importlib.util
        d = os.path.join(EXT, "audioset_tagging_cnn", "pytorch")
        sys.path.insert(0, d)  # for its pytorch_utils; load models.py under its own name, as
        spec = importlib.util.spec_from_file_location("panns_models", os.path.join(d, "models.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # EfficientAT also has "models"
        Cnn14_16k = mod.Cnn14_16k
        self.model = Cnn14_16k(sample_rate=16000, window_size=512, hop_size=160, mel_bins=64,
                               fmin=50, fmax=8000, classes_num=527)
        ck = torch.load(os.path.join(W, "Cnn14_16k.pth"), map_location="cpu", pickle_module=_SafePickle)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def __call__(self, wav16):
        m = self.model
        x = m.logmel_extractor(m.spectrogram_extractor(torch.from_numpy(wav16)[None]))
        x = m.bn0(x.transpose(1, 3)).transpose(1, 3)
        for blk, p in ((m.conv_block1, 2), (m.conv_block2, 2), (m.conv_block3, 2),
                       (m.conv_block4, 2), (m.conv_block5, 2), (m.conv_block6, 1)):
            x = blk(x, pool_size=(p, p), pool_type="avg")
        x = x.mean(3)  # [1, 2048, T]
        emb = F.relu(m.fc1(x.max(2)[0] + x.mean(2)))
        return {"pooled": emb[0].numpy().astype(np.float32), "mms": _mms(x[0])}


MODELS = {"mn10": lambda: EfficientAT("mn10_as"), "mn04": lambda: EfficientAT("mn04_as"), "cnn14": Cnn14}
