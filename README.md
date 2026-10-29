# ISL Fluency Gap — project code

Code for the paper *Mind the Fluency Gap: Measuring the Learner-to-Native Accuracy Drop in Indian Sign
Language Recognition*.

Pipeline (same as your notebook):
**video → MediaPipe Holistic landmarks → normalise → 90-frame sequence → BiLSTM → sign**,
plus speed-based boundary detection and a sliding window for phrases.

---

## 1. Set up (once, on your Mac)

Open Terminal in this folder and run:

```bash
python3 --version                 # must be 3.10, 3.11 or 3.12
python3 -m venv .venv
source .venv/bin/activate         # run this every time you open a new Terminal
pip install -r requirements.txt
```

If `python3 --version` shows 3.13 or newer, install 3.12 from python.org and use `python3.12 -m venv .venv`.

## 2. Practise with fake data (do this today)

```bash
python make_synthetic.py                  # creates fake landmark files for 4 learners + 3 Deaf signers
python run_experiments.py --exp all --quick
python run_continuous.py --quick
python analyse_kinematics.py
python train_final.py --epochs 10
```

⚠️ **Fake data proves the code runs. It proves nothing about real signers.** Every script prints a warning
when fake files are present. Never put these numbers on a slide or in the paper. Delete them before real
data: `python make_synthetic.py --clean`.

## 3. Get the INCLUDE videos (your Deaf-signer data for isolated signs)

INCLUDE contains isolated ISL word signs by **Deaf students** (St. Louis School for the Deaf, Chennai),
licence CC BY 4.0. It is 56.8 GB in total, but split into zip files by category. You only download
the categories that hold your 20 signs (each category is about 1–3 GB).

**What we use from INCLUDE:** only the videos of your chosen signs.
**What we don't use:** its own train/test split (we split by signer), the other categories, and the
pre-extracted pose files (made with a different tool setup; mixing extraction methods would add a
difference between groups that isn't fluency). INCLUDE has **no phrases**, so phrases for the
continuous experiments still come from your own recordings.

```bash
python prepare_include.py categories                  # list categories and sizes
python prepare_include.py download Greetings Colours  # if the internet drops, run it again: it resumes
python prepare_include.py signs                       # which signs are inside, how many videos each
python prepare_include.py import --signs hello thank-you good-morning ... --probe
```

Then **label the signers before extracting landmarks**: open `data/include_signers.csv`, watch each
video, and write which student (1–7) it is in the `student` column. Run
`python prepare_include.py import` again to rename the files. Labels are needed for Experiment 4
(adapt on one Deaf signer, test on a different one).

**Signer IDs:** INCLUDE students become `D11`–`D17` (`D10` = not labelled yet). Use `D1`–`D9` for any
Deaf signers you record yourselves, and `L1`, `L2`, ... for learners.

**Important:** your team must learn each sign **from the INCLUDE videos**, not from another dictionary.
ISL has regional variants; if you learn a different version of a sign, the model will fail for that
reason, not because of fluency.

## 4. Record your own data

**File names matter.** The code reads who signed what from the name:

| Clip type | Pattern | Example |
|---|---|---|
| Isolated sign | `SIGNER_sign_REP.mp4` | `L1_hello_03.mp4` |
| Phrase | `SIGNER_PHRASEID_REP.mp4` | `D2_P04_01.mp4` |

- Signer IDs: `L1, L2, …` for hearing learners, `D1, D2, …` for Deaf signers.
- Use underscores only between the three parts. Two-word signs use a hyphen: `thank-you`.
- Isolated videos go in `data/videos/isolated/`, phrase videos in `data/videos/phrases/`.

**Recording rules (same for every signer):**
- Phone on a stand, landscape, plain wall behind, light from the front. Any frame rate is fine:
  every video is converted to 30 frames per second by time during extraction.
- Match INCLUDE's framing as closely as you can (watch a few of its videos first), so the
  recording setup differs as little as possible between learners and Deaf signers.
- Upper body and both hands in frame the whole time, about 1.5 m from the camera.
- Start each clip with hands resting, sign once, return to rest. Keep isolated clips under ~4 s.
- Keep a log (see `templates/recording_log.csv`).

**Phrase files:** copy `templates/phrases.csv` to `data/phrases.csv` and list your phrases.
Every sign in a phrase must also be one of your isolated signs.

**Boundary labels (for Deaf signers' phrases, and ideally learners' too):** a fluent ISL user marks where
each sign starts and ends. Frame number = time in seconds × 30. The free tool ELAN (used in sign language
research) makes this easier. Save as `data/annotations.csv` in the format of `templates/annotations.csv`
(the `file` column uses the `.npz` name).

## 5. Run on real data

```bash
python make_synthetic.py --clean           # remove fake files first!
python prepare_include.py import           # (after labelling) INCLUDE videos into data/videos/isolated
python extract_landmarks.py                # videos -> landmarks; check results/extraction_quality.csv
python run_experiments.py --exp 1          # fluency gap (works with learners only, too)
python run_experiments.py --exp 4          # few-shot fix (needs Deaf signers)
python run_experiments.py --exp 5          # which body parts matter
python run_experiments.py --exp 1 --speed-aug   # does speed augmentation shrink the gap?
python run_continuous.py                   # boundaries + phrase recognition
python analyse_kinematics.py               # how the groups move differently
python train_final.py && python live_demo.py    # webcam demo
```

Re-record any clip marked **LOW** in the quality report. Full runs take a while (each experiment trains
many models, 3 seeds each). Use `--quick` first to check everything works, then run the full version.

## 6. What each file does

| File | What it does | Paper experiment |
|---|---|---|
| `config.py` | All settings (paths, 90 frames, seeds, epochs) | — |
| `isl/naming.py` | Reads signer / sign / repetition from a file name | — |
| `isl/extract.py` | Runs MediaPipe Holistic on a video | Method: landmarks |
| `isl/features.py` | Normalisation, feature sets, pad/trim to 90 frames | Method: features |
| `isl/data.py` | Loads all clips into arrays | — |
| `isl/models.py` | BiLSTM + Random Forest baseline, speed augmentation | Method: models |
| `isl/continuous.py` | Hand speed, boundary detection + scoring, sliding window, WER | Exp 2, Exp 3 |
| `isl/kinematics.py` | Duration, speed, pauses, facial movement | Exp 5 (part 2) |
| `run_experiments.py` | New-person vs fluency gap, few-shot, feature sets | Exp 1, 4, 5 |
| `run_continuous.py` | Boundary F1 and phrase WER per group | Exp 2, 3 |
| `analyse_kinematics.py` | Group movement statistics | Exp 5 (part 2) |
| `prepare_include.py` | Downloads chosen INCLUDE categories, imports chosen signs, signer labels | Data |
| `extract_landmarks.py` | Batch extraction + quality report | — |
| `train_final.py`, `live_demo.py` | Demo model and webcam demo | Phase 2 demo |
| `make_synthetic.py` | Fake data for testing | Testing only |

**Split this between the four of you, and make sure each person can explain their files line by line.**
In the viva, "the AI wrote it" is not an answer. Change things, break them, and see what happens.

## 7. Design decisions to explain in the paper

- **Same clock for every video.** All videos are converted to 30 fps by time (60 fps: every 2nd frame;
  25 fps INCLUDE: some frames used twice), so speeds and durations are comparable across sources.
- **No time-stretching.** Clips are padded or trimmed to 90 frames, never resampled, because signing speed
  is one of the things being measured. Idle frames before the first and after the last visible hand are cut.
- **Two hand features.** Hand *shape* (relative to the wrist, scaled by hand size) and hand *place*
  (wrist relative to the shoulders, scaled by shoulder width). Wrist-centring alone would throw away where
  the sign is made.
- **Fair splits.** Nobody is ever tested on a model trained on their own clips (leave-one-signer-out).
  In the few-shot experiment, the Deaf signer used for adapting is never the one tested.
- **Fluency gap = (accuracy on a new learner) − (accuracy on a Deaf signer)**, so the normal
  "new person" drop is not counted as fluency.
- **Two models.** If the BiLSTM and the Random Forest show a similar gap, the gap comes from the data,
  not from one model.
- **Boundaries.** A boundary = middle of a slow stretch of hand movement. "Oracle" mode is told how many
  signs there are, which separates *where* boundaries are found from *how many*.
- **Seeds.** Every experiment runs with 3 random seeds; report the mean and spread.
