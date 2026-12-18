import { prepareRecording } from "./dsp.js";
import { embedShifts, predictAvg } from "./classify.js";
import { FEATURES, loadMn10 } from "./mn10.js";
import { Recorder, playClip } from "./recorder.js";
import * as store from "./store.js";
import { SOUNDS, detectLang, strings } from "./i18n.js";

const MAX_SECONDS = 6;
// Shown in About so you can tell which version a phone is running. Keep in step with sw.js VERSION.
const APP_VERSION = 5;
const APP_DATE = "2026-12-18T22:07:00Z"; // when this version was published (shown in the phone's time zone)
// v3: new sound model (mn10). What was learned from the old model's numbers can't be reused.
const LEARN_KEY = "learn-v3";
localStorage.removeItem("learn");
localStorage.removeItem("learn-v2");
// Saved cries keep the sound model's numbers; only those from the current model can be learned from.
const usable = (e) => LABELS.includes(e.actual) && e.model === FEATURES && e.vecs?.length;
// Optional donations to the creator (About tab).
const DONATE = {
  revolut: "https://revolut.me/welton",
  name: "Welton Barbosa",
  iban: "IE25 REVO 9903 6017 9299 60",
};
const LABELS = Object.keys(SOUNDS); // same order as model/head.json
const app = document.getElementById("app");
const tabs = document.getElementById("tabs");

let lang = detectLang();
let T = strings(lang);
const state = {
  tab: "listen",
  phase: "idle", // idle | listening | analysing | result
  notice: null,
  result: null, // { entry, audio }
  entries: [],
  learn: JSON.parse(localStorage.getItem(LEARN_KEY) || "null"), // { check, personal }
  learning: false,
  modelLoading: false,
};
let head = null, modelPromise = null, recorder = null, raf = 0, level = 0;

// ---------- model ----------
function loadModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      state.modelLoading = true;
      const ort = await import("../vendor/ort/ort.wasm.min.mjs");
      ort.env.wasm.numThreads = 1; // GitHub Pages can't enable the cross-origin isolation threads need
      ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href;
      const [h, mel] = await Promise.all(["model/head.json", "model/mn10/mel.json"].map((u) => fetch(u).then((r) => r.json())));
      if (h.features !== FEATURES) throw new Error(`model/head.json is for ${h.features}, not ${FEATURES}`);
      const embed = await loadMn10(ort, "model/mn10/mn10.onnx", mel);
      head = h;
      state.modelLoading = false;
      return embed;
    })().catch((e) => {
      modelPromise = null;
      state.modelLoading = false;
      throw e;
    });
  }
  return modelPromise;
}

function activeWeights() {
  const p = state.learn?.personal;
  return p ? p : { coef: head.coef, intercept: head.intercept };
}

// ---------- listening ----------
async function startListening() {
  state.notice = null;
  state.result = null;
  state.phase = "listening";
  render();
  loadModel().catch(() => {}); // fetch the model while recording
  recorder = new Recorder();
  try {
    await recorder.start({ onLevel: (l) => (level = l) });
  } catch (e) {
    state.phase = "idle";
    state.notice = e.code === "unsupported" ? T.micUnsupported : T.micDenied;
    render();
    return;
  }
  const tick = () => {
    const t = recorder.elapsed();
    const ring = document.querySelector(".ring-fill");
    const pulse = document.querySelector(".pulse");
    if (ring) ring.style.strokeDashoffset = String(1 - Math.min(1, t / MAX_SECONDS));
    if (pulse) pulse.style.setProperty("--level", String(1 + Math.min(0.25, level * 2.5)));
    if (t >= MAX_SECONDS) return stopListening();
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
}

async function stopListening() {
  if (state.phase !== "listening" || !recorder?.ctx) return;
  cancelAnimationFrame(raf);
  state.phase = "analysing";
  render();
  try {
    const { samples, sampleRate } = await recorder.stop();
    await new Promise((r) => setTimeout(r, 30)); // let "Analyzing…" paint
    const prep = prepareRecording(samples, sampleRate);
    if (!prep.audio) {
      state.phase = "idle";
      state.notice = T.quiet;
      return render();
    }
    if (state.modelLoading || !head) render();
    const embed = await loadModel();
    const vecs = await embedShifts(embed, prep.audio);
    const probs = predictAvg(vecs, head, activeWeights());
    const entry = {
      id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
      time: Date.now(),
      probs,
      guess: LABELS[probs.indexOf(Math.max(...probs))],
      actual: null,
      vecs,
      model: FEATURES,
      seconds: prep.seconds,
      personal: !!state.learn?.personal,
    };
    await store.saveEntry(entry);
    state.result = { entry, audio: prep.audio, saved: false };
    state.phase = "result";
  } catch (e) {
    console.error(e);
    state.phase = "idle";
    state.notice = T.error + (e.message || e);
  }
  render();
}

// ---------- feedback & learning ----------
async function setActual(id, actual) {
  const entries = state.entries.length ? state.entries : await store.allEntries();
  const e = entries.find((x) => x.id === id) || state.result?.entry;
  if (!e) return;
  e.actual = actual;
  await store.saveEntry(e);
  if (state.result?.entry.id === id) state.result.saved = true;
  await refreshEntries();
  render();
  relearn();
}

let worker = null;
async function relearn() {
  if (!head) await loadModel().catch(() => {});
  if (!head) return;
  const labelled = state.entries.filter(usable).map((e) => ({ vecs: e.vecs, label: LABELS.indexOf(e.actual) }));
  state.learning = true;
  render();
  worker ??= new Worker(new URL("./learn-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    state.learning = false;
    state.learn = data;
    try {
      localStorage.setItem(LEARN_KEY, JSON.stringify(data));
    } catch {}
    render();
  };
  worker.onerror = (e) => {
    console.error(e);
    state.learning = false;
    render();
  };
  worker.postMessage({ head, labelled });
}

async function refreshEntries() {
  state.entries = await store.allEntries();
}

// ---------- views ----------
const pct = (p) => `${Math.round(p * 100)}%`;
const label = (k) => T.labels[k];

function soundChips(selected, action, id) {
  return `<div class="chips">${LABELS.map(
    (k) => `<button class="chip ${selected === k ? "on" : ""}" data-action="${action}" data-id="${id}" data-label="${k}">${SOUNDS[k].emoji} ${label(k)}</button>`,
  ).join("")}<button class="chip ${selected === "unknown" ? "on" : ""}" data-action="${action}" data-id="${id}" data-label="unknown">${T.dontKnow}</button></div>`;
}

function headline(probs) {
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const [[p1, i1], [p2, i2]] = order;
  if (p1 >= 0.55) return { kicker: T.likely, text: label(LABELS[i1]), key: LABELS[i1] };
  if (p1 >= 0.35 && p1 - p2 >= 0.15) return { kicker: T.maybe, text: label(LABELS[i1]), key: LABELS[i1] };
  return { kicker: T.unsure, text: `${label(LABELS[i1])} ${T.or} ${label(LABELS[i2]).toLowerCase()}`, key: LABELS[i1] };
}

function viewListen() {
  const { phase, result } = state;
  let status = "";
  if (phase === "listening") status = T.listening;
  if (phase === "analysing") status = state.modelLoading ? T.loadingModel : T.analysing;

  if (phase === "result" && result) {
    const { entry } = result;
    const h = headline(entry.probs);
    const s = SOUNDS[h.key];
    const bars = LABELS.map((k, i) => ({ k, p: entry.probs[i] }))
      .sort((a, b) => b.p - a.p)
      .map(({ k, p }) => `<div class="bar"><span>${SOUNDS[k].emoji} ${label(k)}</span><span class="track"><span class="fill" style="width:${Math.max(2, p * 100)}%;background:${SOUNDS[k].color}"></span></span><span class="pct">${pct(p)}</span></div>`)
      .join("");
    return `
      <h1>${T.appName}</h1>
      <section class="card">
        <div class="result-top">
          <div class="emoji" aria-hidden="true">${s.emoji}</div>
          <div><div class="kicker">${h.kicker}</div><div class="what">${h.text}</div><div class="word">“${s.word}”</div></div>
        </div>
        <div class="bars">${bars}</div>
        <button class="btn ghost" data-action="play">${T.playClip}</button>
        ${entry.personal ? `<p class="small muted" style="margin:10px 0 0">${T.learnBadge}</p>` : ""}
      </section>
      <section class="card tip">
        <h2>${T.whatToTry}</h2>
        <p>${T.tips[h.key]}</p>
      </section>
      <section class="card">
        <h2>${T.wasIt}</h2>
        <p class="muted small">${T.wasItHelp}</p>
        ${soundChips(entry.actual ?? (result.saved ? "unknown" : null), "actual", entry.id)}
        ${result.saved ? `<p class="small" style="margin-top:10px">${T.saved}</p>` : ""}
      </section>
      <div class="row"><button class="btn" data-action="listen">🎙️ ${T.again}</button></div>
      <p class="disclaimer">${T.disclaimer}</p>`;
  }

  const busy = phase === "analysing";
  const listening = phase === "listening";
  return `
    <h1>${T.appName}</h1>
    <div class="listen-wrap">
      <p class="muted">${T.listenHint}</p>
      <button class="listen-btn ${busy ? "busy" : ""}" data-action="${listening ? "stop" : "listen"}" ${busy ? "disabled" : ""} aria-label="${listening ? T.stop : T.listen}">
        ${listening ? `<span class="pulse"></span><svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="48" fill="none" stroke="currentColor" stroke-opacity=".25" stroke-width="3"/><circle class="ring-fill" cx="50" cy="50" r="48" fill="none" stroke="currentColor" stroke-width="3" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1" stroke-linecap="round"/></svg>` : ""}
        ${busy ? "…" : listening ? `⏹ ${T.stop}` : `🎙️ ${T.listen}`}
      </button>
      <p class="status">${status}</p>
      ${state.notice ? `<p class="notice">${state.notice}</p>` : ""}
    </div>
    <p class="disclaimer">${T.disclaimer}</p>`;
}

function viewHistory() {
  const es = state.entries;
  const checked = es.filter((e) => LABELS.includes(e.actual));
  const right = checked.filter((e) => e.actual === e.guess).length;
  const lc = state.learn?.check;
  let learnText;
  if (state.learning) learnText = T.learning;
  else if (!lc) learnText = T.learnNeed(Math.max(1, 10 - checked.filter(usable).length));
  else {
    const b = Math.round(lc.base * 100), p = Math.round(lc.personal * 100);
    learnText = state.learn.personal ? T.learnOn(b, p, lc.n) : T.learnOff(b, p, lc.n);
  }
  const fmt = new Intl.DateTimeFormat(lang === "pt" ? "pt-BR" : "en", { dateStyle: "medium", timeStyle: "short" });
  const list = es
    .map((e) => {
      const s = SOUNDS[e.guess];
      const verdict = LABELS.includes(e.actual)
        ? e.actual === e.guess
          ? `<span class="ok">✓ ${label(e.actual)}</span>`
          : `<span class="miss">✗ ${T.actually}: ${label(e.actual)}</span>`
        : `<select data-action="label-select" data-id="${e.id}" aria-label="${T.label}"><option value="">${T.notLabeled}…</option>${LABELS.map((k) => `<option value="${k}">${SOUNDS[k].emoji} ${label(k)}</option>`).join("")}</select>`;
      return `<div class="entry"><div class="emoji" aria-hidden="true">${s.emoji}</div>
        <div class="main"><div>${T.guessed}: <b>${label(e.guess)}</b> <span class="muted small">${pct(Math.max(...e.probs))}</span></div>
        <div class="when">${fmt.format(e.time)}</div><div>${verdict}</div></div>
        <button class="del" data-action="delete" data-id="${e.id}" aria-label="${T.remove}">${T.remove}</button></div>`;
    })
    .join("");
  return `
    <h1>${T.tabHistory}</h1>
    <section class="card"><h2>${T.scoreTitle}</h2><p>${checked.length ? T.score(right, checked.length) : T.scoreNone}</p></section>
    <section class="card"><h2>${T.learnTitle}</h2><p>${learnText}</p>${checked.some((e) => !usable(e)) ? `<p class="small muted">${T.learnOldModel}</p>` : ""}${state.learn?.personal ? `<button class="btn ghost" data-action="reset-learn">${T.learnReset}</button>` : ""}${state.notice === T.learnResetDone ? `<p class="small">${T.learnResetDone}</p>` : ""}</section>
    <section class="card">${list || `<p class="muted">${T.historyEmpty}</p>`}</section>
    <section class="card">
      <p class="small muted">${T.backupHint}</p>
      <div class="row">
        <button class="btn ghost" data-action="export">${T.exportData}</button>
        <label class="btn ghost" style="display:inline-flex;align-items:center">${T.importData}<input type="file" accept="application/json,.json" data-action="import" hidden></label>
        <button class="btn danger" data-action="clear">${T.clearAll}</button>
      </div>
    </section>`;
}

function viewDonate() {
  return `<section class="card donate"><h2>💛 ${T.donateTitle}</h2><p class="small">${T.donateText}</p>
    <a class="btn" href="${DONATE.revolut}" target="_blank" rel="noopener">☕ ${T.donateBtn}</a>
    <div class="donate-row"><div><span class="muted small">${T.donateIban} · ${DONATE.name}</span><b>${DONATE.iban}</b></div>
      <button class="btn ghost copy" data-action="copy" data-copy="${DONATE.iban.replace(/ /g, "")}">${T.copy}</button></div></section>`;
}

function viewAbout() {
  const sounds = LABELS.map((k) => `<div class="sound"><div class="emoji" aria-hidden="true">${SOUNDS[k].emoji}</div><div><b>${label(k)} · “${SOUNDS[k].word}”</b><span class="muted small">${T.tips[k]}</span></div></div>`).join("");
  return `
    <h1>${T.tabAbout}</h1>
    <p class="small muted" data-version="${APP_VERSION}">${T.versionLine.replace("{n}", APP_VERSION).replace("{date}",
      new Intl.DateTimeFormat(lang === "pt" ? "pt-BR" : "en", { dateStyle: "long", timeStyle: "short" }).format(new Date(APP_DATE)))}</p>
    <section class="card"><h2>${T.aboutSounds}</h2><p class="small">${T.aboutSoundsText}</p>${sounds}</section>
    <section class="card"><h2>${T.aboutInstall}</h2><p class="small">${T.aboutInstallText}</p></section>
    <section class="card"><h2>${T.language}</h2><div class="chips">
      <button class="chip ${lang === "pt" ? "on" : ""}" data-action="lang" data-lang="pt">🇧🇷 Português</button>
      <button class="chip ${lang === "en" ? "on" : ""}" data-action="lang" data-lang="en">🇺🇸 English</button></div></section>
    ${viewDonate()}
    <section class="card"><h2>${T.aboutAccuracy}</h2><p class="small">${T.aboutAccuracyText}</p></section>
    <section class="card"><h2>${T.aboutPrivacy}</h2><p class="small">${T.aboutPrivacyText}</p></section>
    <section class="card"><h2>${T.aboutCredits}</h2><p class="small muted">${T.aboutCreditsText}</p></section>
    <p class="disclaimer">${T.disclaimer}</p>`;
}

function render() {
  document.documentElement.lang = lang === "pt" ? "pt-BR" : "en";
  document.title = T.appName;
  app.innerHTML = state.tab === "history" ? viewHistory() : state.tab === "about" ? viewAbout() : viewListen();
  const t = [["listen", "🎙️", T.tabListen], ["history", "📋", T.tabHistory], ["about", "ℹ️", T.tabAbout]];
  tabs.innerHTML = t
    .map(([k, ico, name]) => `<button data-action="tab" data-tab="${k}" ${state.tab === k ? 'aria-current="page"' : ""}><span class="ico" aria-hidden="true">${ico}</span>${name}</button>`)
    .join("");
}

// ---------- events ----------
document.addEventListener("click", async (ev) => {
  const el = ev.target.closest("[data-action]");
  if (!el || el.tagName === "SELECT" || el.tagName === "INPUT") return;
  const { action, id } = el.dataset;
  if (action === "listen") startListening();
  else if (action === "stop") stopListening();
  else if (action === "play" && state.result) playClip(state.result.audio);
  else if (action === "actual") setActual(id, el.dataset.label);
  else if (action === "copy") {
    try {
      await navigator.clipboard.writeText(el.dataset.copy);
      el.textContent = `✓ ${T.copied}`;
    } catch {
      el.textContent = T.copyFailed; // e.g. clipboard blocked: the text is on screen to copy by hand
    }
    setTimeout(() => (el.textContent = T.copy), 1800);
  }
  else if (action === "tab") {
    if (state.phase === "listening") return;
    state.tab = el.dataset.tab;
    if (state.notice === T.learnResetDone) state.notice = null;
    if (state.tab === "history") await refreshEntries();
    render();
    window.scrollTo(0, 0);
  } else if (action === "delete") {
    await store.deleteEntry(id);
    await refreshEntries();
    render();
    relearn();
  } else if (action === "reset-learn") {
    localStorage.removeItem(LEARN_KEY);
    state.learn = { check: state.learn?.check ? { ...state.learn.check, use: false } : null, personal: null, reset: true };
    localStorage.setItem(LEARN_KEY, JSON.stringify(state.learn));
    state.notice = T.learnResetDone;
    render();
  } else if (action === "export") store.exportBackup();
  else if (action === "clear") {
    if (!confirm(T.clearConfirm)) return;
    await store.clearEntries();
    localStorage.removeItem(LEARN_KEY);
    state.learn = null;
    state.result = null;
    await refreshEntries();
    render();
  } else if (action === "lang") {
    lang = el.dataset.lang;
    localStorage.setItem("lang", lang);
    T = strings(lang);
    render();
  }
});

document.addEventListener("change", async (ev) => {
  const el = ev.target;
  if (el.dataset.action === "label-select" && el.value) setActual(el.dataset.id, el.value);
  if (el.dataset.action === "import" && el.files[0]) {
    try {
      const n = await store.importBackup(el.files[0]);
      await refreshEntries();
      alert(T.imported(n));
      relearn();
    } catch (e) {
      alert(T.error + e.message);
    }
    render();
  }
});

// ---------- start ----------
render();
refreshEntries();
store.askPersistence();
if ("serviceWorker" in navigator && location.protocol === "https:") {
  navigator.serviceWorker.register("sw.js").catch(() => {});
}
// Warm the model up in the background so the first Listen is quick.
(window.requestIdleCallback || ((f) => setTimeout(f, 1500)))(() => loadModel().catch(() => {}));
