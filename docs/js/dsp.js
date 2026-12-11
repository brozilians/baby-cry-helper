// Audio preparation, matching ml/extract.py exactly so the browser feeds the model
// the same kind of audio it was trained on.
//
//   raw mic audio -> resample to 8 kHz -> resample to 16 kHz   (scipy.signal.resample_poly)
//   -> keep the cry (trim silence) -> peak-normalise to 0.9 -> pad to >= 1 s

export const MODEL_RATE = 16000;
export const BANDLIMIT_RATE = 8000;

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

// Modified Bessel function of the first kind, order 0 (for the Kaiser window).
function besselI0(x) {
  let sum = 1, term = 1;
  const q = (x / 2) * (x / 2);
  for (let k = 1; k < 200; k++) {
    term *= q / (k * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

function sinc(x) {
  if (x === 0) return 1;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

// scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta)); cutoff relative to Nyquist.
export function firwinKaiser(numtaps, cutoff, beta = 5.0) {
  const h = new Float64Array(numtaps);
  const alpha = (numtaps - 1) / 2;
  const i0b = besselI0(beta);
  let s = 0;
  for (let n = 0; n < numtaps; n++) {
    const m = n - alpha;
    const r = (n - alpha) / alpha;
    const w = besselI0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / i0b;
    h[n] = cutoff * sinc(cutoff * m) * w;
    s += h[n];
  }
  for (let n = 0; n < numtaps; n++) h[n] /= s;
  return h;
}

function outputLen(lenH, inLen, up, down) {
  const inLenCopy = inLen + Math.floor((lenH + (((-lenH % up) + up) % up)) / up) - 1;
  const nt = inLenCopy * up;
  return Math.floor(nt / down) + (nt % down > 0 ? 1 : 0);
}

// scipy.signal.resample_poly(x, up, down) with the default Kaiser(5.0) window, padtype='constant'.
export function resamplePoly(x, up, down) {
  const g = gcd(up, down);
  up /= g;
  down /= g;
  if (up === 1 && down === 1) return Float32Array.from(x);
  const nIn = x.length;
  const nOut = Math.floor((nIn * up) / down) + ((nIn * up) % down ? 1 : 0);
  const maxRate = Math.max(up, down);
  const halfLen = 10 * maxRate;
  const core = firwinKaiser(2 * halfLen + 1, 1 / maxRate);
  const nPrePad = down - (halfLen % down);
  const nPreRemove = Math.floor((halfLen + nPrePad) / down);
  let nPostPad = 0;
  while (outputLen(core.length + nPrePad + nPostPad, nIn, up, down) < nOut + nPreRemove) nPostPad++;
  const h = new Float64Array(nPrePad + core.length + nPostPad);
  for (let i = 0; i < core.length; i++) h[nPrePad + i] = core[i] * up;

  const y = new Float32Array(nOut);
  const lenH = h.length;
  for (let n = 0; n < nOut; n++) {
    const i = (n + nPreRemove) * down; // index in the upsampled, filtered signal
    let acc = 0;
    // taps k with (i - k) divisible by up, i.e. hitting a real (non-zero) input sample
    let k = i % up;
    let j = (i - k) / up;
    if (j >= nIn) {
      const skip = j - nIn + 1;
      k += skip * up;
      j -= skip;
    }
    for (; k < lenH && j >= 0; k += up, j--) acc += h[k] * x[j];
    y[n] = acc;
  }
  return y;
}

// Same as extract.load_16k_mono minus file reading: band-limit through 8 kHz, then 16 kHz.
export function toModelRate(mono, sampleRate) {
  let audio = mono, sr = sampleRate;
  if (sr > BANDLIMIT_RATE) {
    audio = resamplePoly(audio, BANDLIMIT_RATE, sr);
    sr = BANDLIMIT_RATE;
  }
  if (sr !== MODEL_RATE) audio = resamplePoly(audio, MODEL_RATE, sr);
  return audio;
}

export function peakNormaliseAndPad(audio) {
  let peak = 0;
  for (let i = 0; i < audio.length; i++) peak = Math.max(peak, Math.abs(audio[i]));
  const out = new Float32Array(Math.max(audio.length, MODEL_RATE));
  const g = peak > 0 ? 0.9 / peak : 0;
  for (let i = 0; i < audio.length; i++) out[i] = audio[i] * g;
  return out;
}

// Training clips are single vocalisations of ~1-4 s. A phone recording has silence
// around the cry, which would change the features, so keep only the loud part.
export const TRIM = {
  frame: 400, // 25 ms at 16 kHz
  hop: 160, // 10 ms
  minPeakRms: 0.003, // quieter than this overall = nothing heard
  activeRatio: 0.15, // frame counts as sound if rms >= 15% of loudest frame
  margin: 0.15, // seconds kept around the sound
  maxSeconds: 3.5,
  windowSeconds: 3.0,
};

export function trimToSound(audio, cfg = TRIM) {
  const nFrames = Math.max(1, Math.floor((audio.length - cfg.frame) / cfg.hop) + 1);
  const rms = new Float64Array(nFrames);
  let maxR = 0;
  for (let f = 0; f < nFrames; f++) {
    let s = 0;
    const start = f * cfg.hop;
    const end = Math.min(start + cfg.frame, audio.length);
    for (let i = start; i < end; i++) s += audio[i] * audio[i];
    rms[f] = Math.sqrt(s / Math.max(1, end - start));
    maxR = Math.max(maxR, rms[f]);
  }
  if (maxR < cfg.minPeakRms) return { audio: null, reason: "quiet", peakRms: maxR };
  const thr = maxR * cfg.activeRatio;
  let first = 0, last = nFrames - 1;
  while (rms[first] < thr) first++;
  while (rms[last] < thr) last--;
  const m = Math.round((cfg.margin * MODEL_RATE) / cfg.hop);
  first = Math.max(0, first - m);
  last = Math.min(nFrames - 1, last + m);

  const maxFrames = Math.round((cfg.maxSeconds * MODEL_RATE) / cfg.hop);
  if (last - first + 1 > maxFrames) {
    // too long: keep the loudest window
    const win = Math.round((cfg.windowSeconds * MODEL_RATE) / cfg.hop);
    let best = first, bestE = -1, e = 0;
    for (let f = first; f < first + win; f++) e += rms[f] * rms[f];
    for (let s = first; s + win - 1 <= last; s++) {
      if (s > first) e += rms[s + win - 1] ** 2 - rms[s - 1] ** 2;
      if (e > bestE) [bestE, best] = [e, s];
    }
    first = best;
    last = best + win - 1;
  }
  const a = first * cfg.hop;
  const b = Math.min(audio.length, last * cfg.hop + cfg.frame);
  return { audio: audio.slice(a, b), reason: null, peakRms: maxR, start: a / MODEL_RATE, seconds: (b - a) / MODEL_RATE };
}

// Full path for a phone recording.
export function prepareRecording(mono, sampleRate) {
  const at16k = toModelRate(mono, sampleRate);
  const t = trimToSound(at16k);
  if (!t.audio) return t;
  return { ...t, audio: peakNormaliseAndPad(t.audio) };
}
