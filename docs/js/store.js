// Saved results, kept on this phone in IndexedDB.
// entry: { id, time, probs: number[5], guess, actual: label|null|'unknown',
//          vecs: Float32Array[] (one per time shift, see classify.SHIFTS), model, seconds }
// model: "mn10" (960 numbers per shift, version 3+); entries without it are from YAMNet (3072).

const DB = "baby-cry-helper", STORE = "entries";

function open() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: "id" });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function tx(mode, fn) {
  const db = await open();
  return new Promise((resolve, reject) => {
    const t = db.transaction(STORE, mode);
    const out = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(out?.result ?? out);
    t.onerror = () => reject(t.error);
  });
}

export const saveEntry = (e) => tx("readwrite", (s) => s.put(e));
export const deleteEntry = (id) => tx("readwrite", (s) => s.delete(id));
export const clearEntries = () => tx("readwrite", (s) => s.clear());
export async function allEntries() {
  const list = await tx("readonly", (s) => s.getAll());
  return list.sort((a, b) => b.time - a.time);
}

// Ask the browser not to clear our data under storage pressure.
export async function askPersistence() {
  try {
    if (navigator.storage?.persist && !(await navigator.storage.persisted())) await navigator.storage.persist();
  } catch {}
}

export async function exportBackup() {
  const entries = await allEntries();
  const data = { app: "baby-cry-helper", version: 1, exported: new Date().toISOString(),
    entries: entries.map((e) => ({ ...e, vecs: e.vecs.map((v) => Array.from(v, (x) => Math.round(x * 1e5) / 1e5)) })) };
  const blob = new Blob([JSON.stringify(data)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `baby-cry-backup-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

export async function importBackup(file) {
  const data = JSON.parse(await file.text());
  if (data.app !== "baby-cry-helper" || !Array.isArray(data.entries)) throw new Error("not a backup file");
  let n = 0;
  for (const e of data.entries) {
    const len = e.vecs?.[0]?.length;
    const ok = typeof e.id === "string" && Array.isArray(e.vecs) && (len === 960 || len === 3072) && e.vecs.every((v) => Array.isArray(v) && v.length === len);
    if (!ok) continue;
    // the length says which sound model made the numbers, whatever the file claims
    await saveEntry({ ...e, model: len === 960 ? "mn10" : "yamnet", vecs: e.vecs.map((v) => Float32Array.from(v)) });
    n++;
  }
  return n;
}
