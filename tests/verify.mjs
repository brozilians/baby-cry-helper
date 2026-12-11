// Checks that the browser pipeline (docs/js) reproduces the Python pipeline (ml/) on real clips.
// Run: npm test   (needs tests/fixtures.json from ml/export_web.py)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as tf from "@tensorflow/tfjs";
import { toModelRate, peakNormaliseAndPad, resamplePoly, firwinKaiser } from "../docs/js/dsp.js";
import { embed, standardise, softmaxLogits } from "../docs/js/classify.js";
import { personalize, crossCheck } from "../docs/js/personalize.js";

const root = path.dirname(fileURLToPath(import.meta.url));
const web = path.join(root, "..", "docs");
let failed = 0;
const check = (ok, msg) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${msg}`);
  if (!ok) failed++;
};

export async function loadYamnetNode() {
  const dir = path.join(web, "model", "yamnet");
  const mj = JSON.parse(fs.readFileSync(path.join(dir, "model.json")));
  const specs = [], bufs = [];
  for (const g of mj.weightsManifest) {
    specs.push(...g.weights);
    for (const p of g.paths) bufs.push(fs.readFileSync(path.join(dir, p)));
  }
  const all = Buffer.concat(bufs);
  const weightData = all.buffer.slice(all.byteOffset, all.byteOffset + all.byteLength);
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: specs, weightData, format: mj.format }));
}

// 1. DSP primitives vs known scipy values
{
  const h = firwinKaiser(41, 0.5);
  const sum = h.reduce((a, b) => a + b, 0);
  check(Math.abs(sum - 1) < 1e-12 && Math.abs(h[20] - 0.5 / sum) < 0.05, "firwin is normalised and centred");
  const y = resamplePoly(new Float32Array(1000).fill(1), 2, 1);
  check(y.length === 2000 && Math.abs(y[1000] - 1) < 1e-3, "resample_poly keeps DC level and length");
}

// 2. Real clips: audio, then probabilities
const fixtures = JSON.parse(fs.readFileSync(path.join(root, "fixtures.json")));
const head = JSON.parse(fs.readFileSync(path.join(web, "model", "head.json")));
await tf.setBackend("cpu");
const yamnet = await loadYamnetNode();
let maxAudioErr = 0, maxProbErr = 0, sameTop = 0;
for (const fx of fixtures) {
  const audio = peakNormaliseAndPad(toModelRate(Float32Array.from(fx.input), fx.sr));
  const lenOk = audio.length === fx.audio16k.len;
  let abs = 0;
  for (const x of audio) abs += Math.abs(x);
  const headErr = Math.max(...fx.audio16k.head.map((v, i) => Math.abs(v - audio[i * 97])));
  maxAudioErr = Math.max(maxAudioErr, headErr, Math.abs(abs - fx.audio16k.abs_sum) / fx.audio16k.abs_sum);
  if (!lenOk) check(false, `${fx.path}: length ${audio.length} vs ${fx.audio16k.len}`);

  const { vec, frames } = await embed(tf, yamnet, audio);
  const probs = softmaxLogits(standardise(vec, head), head.coef, head.intercept, head.temperature || 1);
  const err = Math.max(...probs.map((p, i) => Math.abs(p - fx.probs[i])));
  maxProbErr = Math.max(maxProbErr, err);
  const top = (p) => p.indexOf(Math.max(...p));
  if (top(probs) === top(fx.probs)) sameTop++;
  console.log(`     ${fx.sr} Hz ${fx.label.padEnd(10)} frames ${frames}/${fx.frames}  JS top ${head.labels[top(probs)].padEnd(10)} prob diff ${err.toFixed(4)}`);
}
check(maxAudioErr < 1e-4, `16 kHz audio matches Python (max rel. error ${maxAudioErr.toExponential(1)})`);
check(maxProbErr < 0.02, `probabilities match Python (max diff ${maxProbErr.toFixed(4)})`);
check(sameTop === fixtures.length, `same top guess on ${sameTop}/${fixtures.length} clips`);

// 3. Personalisation: with strong evidence it should move toward the user's labels
{
  const z = standardise(new Float32Array(3072).fill(0.1), head);
  const before = softmaxLogits(z, head.coef, head.intercept);
  const target = before.indexOf(Math.min(...before));
  const p = personalize(head, Array.from({ length: 8 }, () => ({ z, label: target })), { lam: 3 });
  const after = softmaxLogits(z, p.coef, p.intercept);
  check(after[target] > before[target], `personalisation raises the labelled sound (${before[target].toFixed(3)} -> ${after[target].toFixed(3)})`);
  // regression: labels that are mostly "burp" must not push the other sounds down
  const burp = head.labels.indexOf("burp"), hungry = head.labels.indexOf("hungry");
  const rnd = () => standardise(Float32Array.from({ length: 3072 }, () => Math.random()), head);
  const ex = [...Array(9)].map(() => ({ z: rnd(), label: burp })).concat([...Array(3)].map(() => ({ z: rnd(), label: hungry })));
  const pb = personalize(head, ex);
  const untouched = head.labels.every((_, c) => c === burp || c === hungry || pb.coef[c].every((w, i) => w === head.coef[c][i]));
  check(untouched, "sounds you never labelled keep their original weights");
  const cries = Array.from({ length: 12 }, (_, i) => ({ zs: [z, z], label: i % 2 ? target : (target + 1) % 5 }));
  const cc = crossCheck(head, cries);
  check(cc && cc.n === 12 && cc.base >= 0 && cc.personal >= 0, `cross-check runs on shifted copies (base ${cc?.base}, personal ${cc?.personal})`);
}

console.log(failed ? `\n${failed} check(s) failed` : "\nall checks passed");
process.exit(failed ? 1 : 0);
