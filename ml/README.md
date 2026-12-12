# Baby cry classifier — model prototype

Goal: from a few seconds of microphone audio, guess which of the 5 Dunstan
sounds a baby is making: **hungry (Neh), sleepy (Owh), discomfort (Heh),
gas (Eairh), burp (Eh)**.

## How it works

1. `extract.py`: every `.wav` under `data/<dataset>/.../<class>/` is resampled to 16 kHz
   and passed through **YAMNet**, Google's free pretrained sound model. Each clip
   becomes one 3072-number vector. The folder names are mapped to the 5 labels in
   `labels.py`.
2. `train.py`: small classifiers are trained on those vectors. Cross-validation keeps
   each baby/device on one side of every split, so the score is for a **baby the model
   has never heard**. The headline metric is **balanced accuracy**, where chance is 20%.

```bash
.venv/bin/python extract.py   # ~1 min per 500 clips
.venv/bin/python train.py     # prints scores, saves model.joblib + results.json
```

Environment: Python 3.11 in `.venv`, TensorFlow 2.16.2. That's the last TensorFlow
release with Intel-Mac wheels, and the system Python 3.15 is too new for it.
`.tools/` holds `uv`, which was used to install Python 3.11.

## Result 1: Donate-a-Cry corpus (11 Dec 2026)

457 clips from 221 babies/devices: 382 hungry, 24 tired, 27 discomfort, 16 belly pain, 8 burping.

| Model | Balanced accuracy (new babies) |
|---|---|
| Always say "hungry" | 20% |
| Logistic regression | 18% |
| SVM | 20% |
| Hungry vs. anything else (2 classes, chance 50%) | 46% |

**Verdict: this dataset can't teach the task.** The models score at chance. Likely reasons:
the labels are parents' own guesses submitted through an app, the audio is 8 kHz phone
audio, and there are only 8–27 examples of each non-hungry class.

## Result 2: InfantCry-DBL (11 Dec 2026)

[InfantCry-DBL](https://data.mendeley.com/datasets/x493z8nmwc/1), CC BY 4.0, doi:10.17632/x493z8nmwc.1.
It has 1,551 clips labeled with the 5 Dunstan sounds, unpacked from the zip into two folders:
- `data/dbl_dunstan/`: 337 clips cut from the original Dunstan teaching videos.
- `data/dbl_collected/`: 1,214 clips from CryCeleb2023, online videos and 14 volunteer
  families. Filenames are `<infant id>_<M|F>_<class>.wav`, and the id is used to keep each
  baby in one CV fold.

**Source confound, handled.** In the collected tier, most "sleepy" clips are 16 kHz
CryCeleb audio, while the other sounds are mostly 44.1 kHz. A model could learn the recording
setup instead of the cry. So by default `extract.py` squeezes every clip through 8 kHz
(`BANDLIMIT=0` turns that off). As a control, the 44.1 kHz-only test below still scores 71%.

Balanced accuracy, 8 kHz features (chance = 20%), logistic regression:

| Experiment | Score |
|---|---|
| Train on Dunstan videos only → test on 1,214 other babies | **58%** |
| Train on collected babies → test on Dunstan videos | 77% |
| Collected tier, new babies (grouped by infant) | 62% |
| Same, 44.1 kHz clips only (confound control) | 71% |
| Both tiers, 5-fold (`train.py`, the shipped model) | **70%** (recall 65–77% for every class) |
| Train on DBL → test on Donate-a-Cry parent labels | 11% |

`evaluate.py` reruns all of these. `train.py` trains the final model (`model.joblib`,
logistic regression on DBL only).

**What this means**
- The sounds are learnable: a model trained only on the Dunstan videos recognises the
  same 5 sounds in other babies well above chance.
- About 7 in 10 guesses are right for a baby the model hasn't heard. That's a useful hint,
  but not reliable on its own.
- Caveat: the collected tier's labels come from annotators applying the Dunstan system.
  So 70% means "agrees with Dunstan-trained listeners," not "proven to know what the baby needs."
  Donate-a-Cry's parent-reported reasons don't match these sounds at all (11%). That's
  consistent with the scientific debate around Dunstan.
- "Sleepy" is the most common wrong guess for the other sounds (it's 46% of the training data).

## Result 3: the app's real audio path (11 Dec 2026)

`phone_path_eval.py` scored 700 random DBL clips the way the app records them: 1 s of silence
added on each side, then the app's trimming. Every clip was scored by a fold model that never saw it.

| Audio path | Balanced accuracy |
|---|---|
| Clean dataset clips | 68.8% |
| Phone-style recording, one pass | 63.8% |
| Same, no margin around the trimmed cry | 62.9% |
| Phone-style recording, average over 4 time shifts (0/0.12/0.24/0.36 s) | **66.9%** |

The drop happens because YAMNet analyzes ~1 s windows every 0.48 s, so on a short cry the
answer depends on where the cry lands in those windows. The app therefore averages 4 shifted
copies (`SHIFTS` in `docs/js/classify.js`).

## Personalization simulation

`personalize_sim.py` fine-tunes the classifier on k labeled examples from an unseen part of the
data, pulled toward the base weights with strength lam. With a weak pull it gets worse
(overfitting). With lam = 3 it changes results by about ±2%. Because the simulated "new baby"
is really many babies, the real per-baby effect is unknown. The app uses lam = 3 and only
switches to the personalized classifier when a 5-fold check on the user's own labels says it is better.

## Result 4: fixing "everything is burp" on real phones (11 Dec 2026)

On a real phone, the first app version answered "burp" with ~100% confidence for almost every
sound. There were three causes:

1. **Duplicated phone clips labeled burp.** The 20 clips at 8 kHz in InfantCry-DBL are exact
   copies of Donate-a-Cry phone-app recordings (YAMNet embedding distance 0.0), all filed as
   "eh"/burp. The model learned "sounds like a phone recording → burp". They are now excluded.
2. **Fragile on phone-quality audio.** On simulated phone recordings (`augment.py`: cheap-mic
   EQ, room echo, 0–25 dB background noise, silence plus the app's trimming), the clean-trained
   model fell from 70% to **39%** balanced accuracy. Training on clean clips plus 4 phone-like
   copies of each clip (`train_aug.py`) brings that to **57%**, with 69% on clean clips.
3. **Overconfidence.** On real phone recordings some standardized features reached 300 (vs
   about ±5 in training), and one feature alone could make an answer "100% sure". Features
   are now capped at ±6 (training and app), and a temperature of 1.38 calibrates the
   confidence. Shown 55–80% → right 68% of the time; shown 80–100% → right 85% of the time.

On 457 real phone recordings (Donate-a-Cry), the share of "burp" answers dropped from 49% to 29%.

In the app, the personalization check could also lock onto one sound: it used plain accuracy,
so "always burp" won if most labels were burp. It now uses balanced accuracy. It needs at
least 3 labels each for 2 sounds and a 5-point gain, and it never changes sounds the parent
didn't label. Anything learned under the old rule is discarded.

## Result 5: better pretrained sound models (12 Dec 2026)

After the burp fix the app answered "sleepy" for almost everything on a real phone, so we
compared YAMNet with other models pretrained on AudioSet. The recipe is the same for all of
them: same clips, the same 4 phone-like copies per clip (identical audio, checked), grouped
5-fold CV, and the same classifier (`compare_extract.py`, `embedders.py`, `compare_train.py`).
Balanced accuracy, chance = 20%:

| Sound model | Size | Clean | Phone-sim | Most-picked sound on real phone recordings |
|---|---|---|---|---|
| YAMNet (in the app) | 3.7M params, 14 MB | 69% | 57% | 29% |
| EfficientAT mn04 | 1.0M params, 4 MB | 76% | 69% | 28% |
| EfficientAT mn10 | 4.9M params, 19 MB | 79–80% | 73–74% | 26–29% |
| PANNs CNN14 (16 kHz) | 81M params, 330 MB | 78% | 74% | 34–38% |

(EfficientAT rows use the model's pooled embedding with C=0.01–0.03; CNN14 uses
mean/std/max over time. The full grid is in `results_cmp.json`. C was chosen on the CV folds,
so these scores are slightly optimistic, but every C beats YAMNet by 10+ points.)

- EfficientAT mn10 gains about 16 points on phone-quality audio, at YAMNet's size and speed
  (0.08 s per cry on a laptop CPU). CNN14 is no better and 20× larger.
- On real phone recordings (Donate-a-Cry, parents' guesses as labels) every model is near
  chance, so that set can't confirm the gain. A real check needs labeled cries from the
  app itself.

**Since app version 4 the app uses mn10** (`FEATURES=mn10 train_aug.py --export`, C=0.03,
temperature 0.88; `export_mn10.py` writes the ONNX model and mel filters and checks the
NumPy front end, ONNX Runtime and the training features against each other). Answers shown
at 80–100% were right 92% of the time on phone-sim, 55–80% → 71%.

Model code and weights (`ml/.ext/`, not committed) come from
https://github.com/fschmid56/EfficientAT and https://github.com/qiuqiangkong/audioset_tagging_cnn.

## The plan that actually matters: learn your own baby

Public data will at best give a rough starting point. The app should let you tap
what the cry really was after each guess, then retrain on your son's labeled
recordings. Per-baby data is the most likely route to useful accuracy.
