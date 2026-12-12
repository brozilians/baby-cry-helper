// Offline support: keeps the app and the sound model on the phone after the first visit.
// Bump VERSION whenever any file changes so phones pick up the new version.
const VERSION = "v4"; // v4: EfficientAT mn10 sound model. Keep in step with APP_VERSION in js/app.js
const SHELL = `shell-${VERSION}`;
const MODEL = "model-mn10-1"; // the sound model + its runtime (~27 MB) rarely change; kept across app updates

const SHELL_FILES = [
  "./", "index.html", "styles.css", "manifest.webmanifest", "model/head.json",
  "js/app.js", "js/dsp.js", "js/classify.js", "js/recorder.js", "js/recorder-worklet.js",
  "js/store.js", "js/i18n.js", "js/mn10.js", "model/mn10/mel.json", "js/personalize.js", "js/learn-worker.js",
  "icons/icon-192.png", "icons/icon-512.png", "icons/apple-touch-icon.png",
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== SHELL && k !== MODEL).map((k) => caches.delete(k))))
      .then(() => self.clients.claim()),
  );
});

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  const isModel = url.pathname.endsWith(".onnx") || url.pathname.includes("/vendor/ort/");
  e.respondWith(
    caches.match(e.request, { ignoreSearch: true }).then(
      (hit) =>
        hit ||
        fetch(e.request).then((res) => {
          if (res.ok) {
            const copy = res.clone();
            caches.open(isModel ? MODEL : SHELL).then((c) => c.put(e.request, copy));
          }
          return res;
        }),
    ),
  );
});
