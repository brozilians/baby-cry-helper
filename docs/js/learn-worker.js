// Personalisation runs here so the screen never freezes while it trains.
import { personalize, crossCheck, flatten } from "./personalize.js";
import { standardise } from "./classify.js";

self.onmessage = (e) => {
  const { head, labelled } = e.data; // labelled: [{ vecs: Float32Array[], label: index }]
  const cries = labelled.map((x) => ({ zs: x.vecs.map((v) => standardise(v, head)), label: x.label }));
  const check = crossCheck(head, cries);
  let personal = null;
  if (check && check.personal > check.base) {
    const p = personalize(head, flatten(cries));
    personal = { coef: p.coef.map((r) => Array.from(r)), intercept: Array.from(p.intercept) };
  }
  self.postMessage({ check, personal });
};
