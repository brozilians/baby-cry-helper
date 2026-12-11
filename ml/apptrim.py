"""The app's silence trimming (web docs/js/dsp.js trimToSound), in numpy."""
import numpy as np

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

