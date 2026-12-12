# Baby Cry Helper

A web app that listens to a baby's first sounds and suggests which of the 5
[Dunstan Baby Language](https://en.wikipedia.org/wiki/Dunstan_Baby_Language) sounds it is:
**hungry ("Neh"), sleepy ("Owh"), uncomfortable ("Heh"), gas ("Eairh"), or needs to burp ("Eh")**.
It runs entirely in the phone's browser. No audio is ever uploaded. Add it to the Home Screen
and it works like an app, offline too.

> A helper, not a diagnosis. If the crying seems unusual, or your baby has a fever, isn't
> feeding, or you're worried, contact your pediatrician.

## How it works

1. The phone records up to 6 s with the browser's voice processing switched off.
2. `docs/js/dsp.js` band-limits the audio to 8 kHz, resamples it to 16 kHz (a port of
   `scipy.signal.resample_poly`), trims away silence and normalizes the level. This matches
   how the training clips were prepared.
3. The [EfficientAT](https://github.com/fschmid56/EfficientAT) mn10 sound model (pretrained on
   AudioSet) turns the clip into 960 numbers. `docs/js/mn10.js` computes its log-mel
   spectrogram, and the network runs in ONNX Runtime Web. This is done for 4 copies of the
   clip with a little silence added in front, and the answers are averaged. Up to version 3
   the app used Google's YAMNet; see Result 5 in `ml/README.md`.
4. A logistic-regression classifier (`docs/model/head.json`, trained in `ml/`) gives the
   probabilities for the 5 sounds.
5. **Learning your baby:** after each guess you can tell the app what it really was. Once
   there are 10 or more labeled cries, a background worker tests whether nudging the
   classifier toward your labels improves accuracy *on your own labels* (5-fold check).
   The personalized version is only used if it wins.

History, labels and what the app learned are stored in the browser's IndexedDB on the phone.
The History tab can save and restore a backup.

## Accuracy

Accuracy is measured on babies the model never saw during training, using balanced accuracy
(random guessing = 20%). The full write-up is in [`ml/README.md`](ml/README.md).

- About **80%** on 1,531 clean clips from InfantCry-DBL (YAMNet, the previous model: 69%).
- On simulated *phone-quality* audio (room echo, background noise, cheap mic): about **74%**
  (YAMNet: 57%). The model is trained on clean clips plus phone-like copies, and its
  confidence is calibrated: answers shown at 80% or more were right 92% of the time.
- On real phone recordings with parents' guesses as labels (Donate-a-Cry), every model
  tested is near chance, so the gain on real phones is not yet confirmed.
- **58%** when trained only on the Dunstan teaching videos and tested on other babies.
- Simulated personalization gave little gain (±2%), which is why the app checks itself
  before using it.

## Project layout

```
docs/       the app (static files, served by GitHub Pages from this folder)
  js/       dsp.js, mn10.js, classify.js, recorder.js, personalize.js, store.js, i18n.js, app.js
  model/    mn10/ (ONNX model, 12 MB, and its mel filters) and head.json (classifier)
  vendor/   ort/ (ONNX Runtime Web, wasm build)
ml/         Python: feature extraction, training, evaluation, export (see ml/README.md)
tests/      npm test: checks the JavaScript pipeline against Python on real clips
```

## Develop

```bash
python3 -m http.server 8766 --directory docs   # then open http://localhost:8766
npm install && npm test                        # needs tests/fixtures.json from ml/export_web.py
```

After changing anything in `docs/`, bump `VERSION` in `docs/sw.js` and `APP_VERSION`/`APP_DATE`
in `docs/js/app.js` so installed copies update and show the new version in About.
To rebuild the model: `ml/compare_extract.py`, then `FEATURES=mn10 ml/train_aug.py --export`,
`ml/export_web.py` and `ml/export_mn10.py` (run from `ml/`).

## Credits

- Sound model: EfficientAT mn10 by Florian Schmid et al. (MIT), pretrained on AudioSet,
  running in ONNX Runtime Web (MIT). Previously: YAMNet by Google (Apache 2.0).
- Training data: *InfantCry-DBL*, Mohammed Tawfik, Mendeley Data, doi:10.17632/x493z8nmwc.1, CC BY 4.0.
- Also evaluated: the Donate-a-Cry corpus (github.com/gveres/donateacry-corpus).
