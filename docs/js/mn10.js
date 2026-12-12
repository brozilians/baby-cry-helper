// EfficientAT mn10 (Schmid et al., MIT licence), pretrained on AudioSet: 16 kHz audio -> 960 numbers.
// The front end below mirrors ml/export_mn10.py `logmel` (checked number for number in npm test);
// the network runs in ONNX Runtime Web. `ort` is passed in so the same code runs in Node tests.
import { resamplePoly } from "./dsp.js";

export const FEATURES = "mn10";
export const DIM = 960;

// In-place iterative radix-2 FFT on (re, im).
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

// Log-mel spectrogram, [128 bands x T frames] row-major, as EfficientAT's AugmentMelSTFT (eval mode).
export function logmel(audio16k, mel) {
  const { n_fft: N, win: W, hop: H, bands } = mel;
  const x32 = resamplePoly(audio16k, 2, 1); // the model was trained on 32 kHz audio
  const n = x32.length - 1, half = N / 2;
  const pre = new Float64Array(n); // preemphasis: y[i] = x[i+1] - 0.97 x[i]
  for (let i = 0; i < n; i++) pre[i] = x32[i + 1] - 0.97 * x32[i];
  const padded = new Float64Array(n + N); // reflect padding by n_fft / 2 on both sides (torch.stft center=True)
  for (let i = 0; i < half; i++) padded[i] = pre[half - i];
  padded.set(pre, half);
  for (let i = 0; i < half; i++) padded[half + n + i] = pre[n - 2 - i];
  const win = new Float64Array(N); // hann(800, periodic=False), centred in 1024
  const left = (N - W) >> 1;
  for (let i = 0; i < W; i++) win[left + i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (W - 1));

  const T = 1 + Math.floor((padded.length - N) / H);
  const out = new Float32Array(bands.length * T);
  const re = new Float64Array(N), im = new Float64Array(N), power = new Float64Array(half + 1);
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < N; i++) { re[i] = padded[t * H + i] * win[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k <= half; k++) power[k] = re[k] * re[k] + im[k] * im[k];
    for (let b = 0; b < bands.length; b++) {
      const { start, w } = bands[b];
      let s = 0;
      for (let k = 0; k < w.length; k++) s += w[k] * power[start + k];
      out[b * T + t] = (Math.log(s + 1e-5) + 4.5) / 5;
    }
  }
  return { data: out, frames: T };
}

// model: URL (browser) or bytes (Node). Returns embed(audio16k) -> Float32Array(960).
export async function loadMn10(ort, model, mel) {
  const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  return async function embed(audio16k) {
    const { data, frames } = logmel(audio16k, mel);
    const input = new ort.Tensor("float32", data, [1, 1, mel.bands.length, frames]);
    const out = await session.run({ mel: input });
    const v = Float32Array.from(out.embedding.data);
    input.dispose?.();
    out.embedding.dispose?.();
    return v;
  };
}
