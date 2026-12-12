// Sound-model embedding (js/mn10.js) -> standardise -> logistic regression (ml/train_aug.py).

// Capped at +-head.clip, as in training: unusual phone audio pushed some features to 300.
export function standardise(vec, head) {
  const z = new Float64Array(vec.length);
  const cap = head.clip || Infinity;
  for (let i = 0; i < vec.length; i++) z[i] = Math.max(-cap, Math.min(cap, (vec[i] - head.mean[i]) / head.scale[i]));
  return z;
}

// Temperature T calibrates confidence: "80% sure" should be right ~80% of the time (ml/train_aug.py, head.json).
export function softmaxLogits(z, W, b, T = 1) {
  const logits = W.map((row, c) => {
    let s = b[c];
    for (let i = 0; i < z.length; i++) s += row[i] * z[i];
    return s / T;
  });
  const mx = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - mx));
  const tot = e.reduce((a, x) => a + x, 0);
  return e.map((x) => x / tot);
}

// Averaging the answers for 4 copies with a little silence added in front makes the
// result less sensitive to exactly where the cry starts. The training data had the same
// shifts (ml/augment.py).
export const SHIFTS = [0, 0.12, 0.24, 0.36]; // seconds of silence added in front

// embed: (16 kHz Float32Array) -> Promise<Float32Array>, e.g. from loadMn10
export async function embedShifts(embed, audio16k) {
  const vecs = [];
  for (const s of SHIFTS) {
    const lead = Math.round(s * 16000);
    const a = new Float32Array(Math.max(16000, lead + audio16k.length));
    a.set(audio16k, lead);
    vecs.push(await embed(a));
  }
  return vecs;
}

// Average the class probabilities over the shifted copies.
export function predictAvg(vecs, head, weights = head) {
  const sum = new Array(weights.coef.length).fill(0);
  const T = head.temperature || 1;
  for (const v of vecs) softmaxLogits(standardise(v, head), weights.coef, weights.intercept, T).forEach((p, i) => (sum[i] += p));
  return sum.map((s) => s / vecs.length);
}
