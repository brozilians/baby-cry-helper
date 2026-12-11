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
3. Google's [YAMNet](https://www.kaggle.com/models/google/yamnet) sound model runs in
   TensorFlow.js and turns the clip into 3,072 numbers.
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

- About **70%** on 1,551 clips from InfantCry-DBL.
- About **67%** along the app's real recording path (silence trimming plus 4-shift averaging), measured on 700 clips.
- On simulated *phone-quality* audio (room echo, background noise, cheap mic): about **57%**. The model is trained on clean clips plus phone-like copies, and its confidence is calibrated (see Result 4 in ml/README.md).
- **58%** when trained only on the Dunstan teaching videos and tested on other babies.
- Simulated personalization gave little gain (±2%), which is why the app checks itself
  before using it.

## Project layout

```
docs/       the app (static files, served by GitHub Pages from this folder)
  js/       dsp.js, classify.js, recorder.js, personalize.js, store.js, i18n.js, app.js
  model/    yamnet/ (TF.js graph model, 14 MB) and head.json (classifier)
ml/         Python: feature extraction, training, evaluation, export (see ml/README.md)
tests/      npm test: checks the JavaScript pipeline against Python on real clips
```

## Develop

```bash
python3 -m http.server 8766 --directory docs   # then open http://localhost:8766
npm install && npm test                        # needs tests/fixtures.json from ml/export_web.py
```

After changing anything in `docs/`, bump `VERSION` in `docs/sw.js` so installed copies update.

## Credits

- Sound model: YAMNet by Google, Apache 2.0, running in TensorFlow.js (Apache 2.0).
- Training data: *InfantCry-DBL*, Mohammed Tawfik, Mendeley Data, doi:10.17632/x493z8nmwc.1, CC BY 4.0.
- Also evaluated: the Donate-a-Cry corpus (github.com/gveres/donateacry-corpus).
