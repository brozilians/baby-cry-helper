// Learn your own baby: nudge the classifier toward the sounds you labelled.
// Same algorithm as ml/personalize_sim.py. Simulations there showed fine-tuning helps
// little and can hurt when pushed hard, so it's kept close to the base model (lam = 3)
// and the app only uses it when a cross-check on your own labels says it does better.

export const LAM = 3;

// examples: [{ z: standardised Float64Array, label: class index }]
export function personalize(head, examples, { lam = LAM, steps = 300, lr = 0.01 } = {}) {
  const C = head.coef.length, D = head.coef[0].length, N = examples.length;
  const W0 = head.coef, b0 = head.intercept;
  const W = W0.map((r) => Float64Array.from(r)), b = Float64Array.from(b0);
  const mW = W.map(() => new Float64Array(D)), vW = W.map(() => new Float64Array(D));
  const mb = new Float64Array(C), vb = new Float64Array(C);
  const counts = new Array(C).fill(0);
  for (const e of examples) counts[e.label]++;
  let swSum = 0;
  const sw = examples.map((e) => 1 / counts[e.label]);
  for (const s of sw) swSum += s;
  for (let i = 0; i < N; i++) sw[i] /= swSum; // every labelled sound counts equally

  const gW = W.map(() => new Float64Array(D)), gb = new Float64Array(C), logit = new Float64Array(C);
  for (let t = 1; t <= steps; t++) {
    for (let c = 0; c < C; c++) {
      for (let i = 0; i < D; i++) gW[c][i] = lam * (W[c][i] - W0[c][i]);
      gb[c] = lam * (b[c] - b0[c]);
    }
    for (let n = 0; n < N; n++) {
      const z = examples[n].z;
      let mx = -Infinity;
      for (let c = 0; c < C; c++) {
        let s = b[c];
        const row = W[c];
        for (let i = 0; i < D; i++) s += row[i] * z[i];
        logit[c] = s;
        if (s > mx) mx = s;
      }
      let tot = 0;
      for (let c = 0; c < C; c++) tot += (logit[c] = Math.exp(logit[c] - mx));
      for (let c = 0; c < C; c++) {
        if (!counts[c]) continue; // never labelled: leave that sound as the base model has it
        const g = (logit[c] / tot - (c === examples[n].label ? 1 : 0)) * sw[n];
        if (g === 0) continue;
        const gr = gW[c];
        for (let i = 0; i < D; i++) gr[i] += g * z[i];
        gb[c] += g;
      }
    }
    const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
    const adam = (P, G, M, V, i) => {
      M[i] = 0.9 * M[i] + 0.1 * G[i];
      V[i] = 0.999 * V[i] + 0.001 * G[i] * G[i];
      P[i] -= (lr * (M[i] / c1)) / (Math.sqrt(V[i] / c2) + 1e-8);
    };
    for (let c = 0; c < C; c++) for (let i = 0; i < D; i++) adam(W[c], gW[c], mW[c], vW[c], i);
    for (let c = 0; c < C; c++) adam(b, gb, mb, vb, c);
  }
  return { ...head, coef: W, intercept: b };
}

// Average-probability prediction over a cry's shifted copies (see classify.SHIFTS).
function predictCry(zs, W, b) {
  const sum = new Float64Array(W.length);
  for (const z of zs) {
    const logit = W.map((row, c) => {
      let s = b[c];
      for (let i = 0; i < z.length; i++) s += row[i] * z[i];
      return s;
    });
    const mx = Math.max(...logit);
    const e = logit.map((l) => Math.exp(l - mx));
    const tot = e.reduce((a, x) => a + x, 0);
    e.forEach((x, c) => (sum[c] += x / tot));
  }
  return sum.indexOf(Math.max(...sum));
}

// Each labelled cry becomes one training example per shifted copy (free augmentation).
export const flatten = (cries) => cries.flatMap((c) => c.zs.map((z) => ({ z, label: c.label })));

// Does personalising beat the base model on *your* labelled cries? k-fold check, keeping
// all copies of a cry on the same side. Scored by balanced accuracy (each sound counts
// equally), so "always say burp" can't win just because most labels were burp.
// Returns null until there's enough data. cries: [{ zs: [standardised vectors], label }]
export const MIN_PER_SOUND = 3, MIN_SOUNDS = 2, MIN_GAIN = 0.05;

export function crossCheck(head, cries, { folds = 5, minExamples = 10 } = {}) {
  const per = {};
  for (const e of cries) per[e.label] = (per[e.label] || 0) + 1;
  const enough = Object.values(per).filter((n) => n >= MIN_PER_SOUND).length;
  if (cries.length < minExamples || enough < MIN_SOUNDS) return null;
  const k = Math.min(folds, cries.length);
  const right = { base: {}, personal: {} };
  const guessed = new Set();
  for (let f = 0; f < k; f++) {
    const train = cries.filter((_, i) => i % k !== f);
    const test = cries.filter((_, i) => i % k === f);
    const p = personalize(head, flatten(train));
    for (const e of test) {
      const pb = predictCry(e.zs, head.coef, head.intercept);
      const pp = predictCry(e.zs, p.coef, p.intercept);
      guessed.add(pp);
      if (pb === e.label) right.base[e.label] = (right.base[e.label] || 0) + 1;
      if (pp === e.label) right.personal[e.label] = (right.personal[e.label] || 0) + 1;
    }
  }
  const labels = Object.keys(per);
  const bal = (r) => labels.reduce((a, l) => a + (r[l] || 0) / per[l], 0) / labels.length;
  const base = bal(right.base), personal = bal(right.personal);
  // only switch on when it's clearly better and still tells sounds apart
  const use = personal >= base + MIN_GAIN && guessed.size >= 2;
  return { n: cries.length, base, personal, use };
}
