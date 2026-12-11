// YAMNet embeddings -> clip vector -> standardise -> logistic regression (ml/train.py).
// `tf` is passed in so the same code runs in the browser and in Node tests.

export const EMB = 1024;

// mean, std (population, like numpy) and max over YAMNet frames -> 3072 numbers
export function clipVector(emb, nFrames) {
  const v = new Float32Array(3 * EMB);
  for (let d = 0; d < EMB; d++) {
    let s = 0, mx = -Infinity;
    for (let f = 0; f < nFrames; f++) {
      const x = emb[f * EMB + d];
      s += x;
      if (x > mx) mx = x;
    }
    const mean = s / nFrames;
    let ss = 0;
    for (let f = 0; f < nFrames; f++) {
      const dx = emb[f * EMB + d] - mean;
      ss += dx * dx;
    }
    v[d] = mean;
    v[EMB + d] = Math.sqrt(ss / nFrames);
    v[2 * EMB + d] = mx;
  }
  return v;
}

// Capped at +-head.clip, as in training: unusual phone audio pushed some features to 300.
export function standardise(vec, head) {
  const z = new Float64Array(vec.length);
  const cap = head.clip || Infinity;
  for (let i = 0; i < vec.length; i++) z[i] = Math.max(-cap, Math.min(cap, (vec[i] - head.mean[i]) / head.scale[i]));
  return z;
}

// T > 1 softens over-confident answers (fitted in ml/train_aug.py, stored in head.json).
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

export async function loadYamnet(tf, url) {
  return tf.loadGraphModel(url);
}

// YAMNet looks at ~1 s windows every 0.48 s, so on a short cry the answer depends on
// where the cry falls in those windows. Averaging 4 shifted copies fixes most of that:
// on the app's recording path it lifted accuracy from 64% to 67% (ml/phone_path_eval.py).
export const SHIFTS = [0, 0.12, 0.24, 0.36]; // seconds of silence added in front

export async function embedShifts(tf, yamnet, audio16k) {
  const vecs = [];
  for (const s of SHIFTS) {
    const lead = Math.round(s * 16000);
    const a = new Float32Array(Math.max(16000, lead + audio16k.length));
    a.set(audio16k, lead);
    vecs.push((await embed(tf, yamnet, a)).vec);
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

// Returns the clip vector and YAMNet's frame count for one prepared 16 kHz clip.
export async function embed(tf, yamnet, audio16k) {
  const input = tf.tensor1d(audio16k);
  const [scores, emb, spec] = yamnet.execute(input, ["Identity:0", "Identity_1:0", "Identity_2:0"]);
  const data = await emb.data();
  const n = emb.shape[0];
  tf.dispose([input, scores, emb, spec]);
  return { vec: clipVector(data, n), frames: n };
}
