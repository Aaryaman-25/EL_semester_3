"""
Trains the CONTINUOUS signing model (no pauses needed) and tests it.

  python train_continuous.py                  # train on everyone
  python train_continuous.py --exclude L2     # leave L2 out completely, then test on L2 (a 'new user')

What it uses:
  data/landmarks/isolated/   single-sign clips (INCLUDE Deaf students + your webcam clips)
  data/landmarks/demo/       'nothing' clips (random non-sign movements), if you recorded any
  data/landmarks/phrases/    REAL continuous phrases (record_phrases.py), used only for TESTING

Tests it reports (also saved to results/continuous_model_eval.csv):
  1. practice sentences built from the test person's clips  -> word error rate (WER)
  2. single signs from the test person                       -> accuracy
  3. REAL recorded phrases                                    -> WER (the most honest test)
WER = (wrong + missing + extra words) / true number of words. 0 = perfect, lower is better.

Saves models/continuous.pt  (or models/continuous_without_L2.pt with --exclude L2).
Then run:  python live_continuous.py   (add --model models/continuous_without_L2.pt to test yourself)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
from isl import naming
from isl.data import load_npz
from isl.features import active_range, frame_features
from isl.tagger import BLANK, Clip, FrameTagger, decode, make_sentence, word_error_rate

LM_DEMO = config.DATA / "landmarks" / "demo"


def load_clips(folder, feature_set, label_of):
    clips = []
    for f in sorted(Path(folder).glob("*.npz")):
        try:
            meta = naming.parse(f)
        except ValueError:
            continue
        arrays = load_npz(f)
        a, b = active_range(arrays)
        feats = frame_features(arrays, feature_set)[a:b]
        if len(feats) >= 6:
            clips.append(Clip(feats, label_of(meta["label"]), meta["signer"], f.name))
    return clips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="*", default=[], help="signer IDs to leave out of training, e.g. L2")
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--epochs", type=int, default=30, help="training rounds (each = 400 new practice sentences)")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="5 rounds only, to check it runs")
    args = ap.parse_args()
    exclude = {s.upper() for s in args.exclude}
    epochs = 5 if args.quick else args.epochs

    # ---- load clips
    names = set()
    for f in Path(config.LM_ISOLATED).glob("*.npz"):
        try:
            names.add(naming.parse(f)["label"])
        except ValueError:
            pass
    signs = sorted(names - {"nothing"})
    if not signs:
        raise SystemExit("No single-sign clips found in data/landmarks/isolated/. Run extract_landmarks.py first.")
    sign_id = {s: i + 1 for i, s in enumerate(signs)}
    all_signs = load_clips(config.LM_ISOLATED, args.features, lambda l: sign_id.get(l, BLANK))
    all_signs = [c for c in all_signs if c.label != BLANK]
    nothing = load_clips(LM_DEMO, args.features, lambda l: BLANK) if LM_DEMO.exists() else []

    train_s = [c for c in all_signs if c.signer not in exclude]
    train_n = [c for c in nothing if c.signer not in exclude]
    if exclude:
        test_s = [c for c in all_signs if c.signer in exclude]
        test_n = [c for c in nothing if c.signer in exclude]
        if not test_s:
            raise SystemExit(f"No clips from {sorted(exclude)} found, so there is nothing to test on.")
    else:                                       # no one excluded: hold back 15% of clips for testing
        rng = np.random.default_rng(args.seed)
        held = rng.random(len(all_signs)) < 0.15
        test_s = [c for c, h in zip(all_signs, held) if h]
        train_s = [c for c, h in zip(all_signs, held) if not h]
        test_n = []

    print(f"Signs ({len(signs)}): {', '.join(signs)}")
    print(f"Training: {len(train_s)} sign clips from {sorted({c.signer for c in train_s})}, "
          f"{len(train_n)} 'nothing' clips")
    print(f"Testing:  {len(test_s)} sign clips from {sorted({c.signer for c in test_s})}"
          + ("  (never seen in training)" if exclude else "  (held-back clips; same people as training)"))

    # ---- train
    model = FrameTagger(signs, args.features)
    print(f"\nTraining for {epochs} rounds...")
    model.fit(train_s, train_n, epochs=epochs, seed=args.seed)

    # ---- test 1: practice sentences from the test clips
    rows = []
    rng = np.random.default_rng(1234)
    wers, frame_acc = [], []
    for _ in range(200):
        x, y = make_sentence(test_s, test_n, rng, p_nothing=0.2 if test_n else 0)
        probs = model.frame_probs(x)
        pred = [d["sign"] for d in decode(probs, signs, min_conf=args.min_conf) if d["accepted"]]
        # true word sequence = sign labels in order, collapsing repeats separated by IGNORE edges
        seq, prev = [], None
        for lab in y:
            if lab == BLANK:
                prev = None
            elif lab > 0 and lab != prev:
                seq.append(signs[lab - 1])
                prev = lab
        scored = y != -100
        frame_acc.append(float(np.mean(probs.argmax(1)[scored] == y[scored])))
        wers.append(word_error_rate(pred, seq))
    rows.append({"test": "practice sentences (stitched)", "items": 200,
                 "WER": np.mean(wers), "frame_accuracy": np.mean(frame_acc)})

    # ---- test 2: single signs
    correct = 0
    for c in test_s:
        pred = [d["sign"] for d in decode(model.frame_probs(c.feats), signs, min_conf=args.min_conf)
                if d["accepted"]]
        correct += pred == [signs[c.label - 1]]
    rows.append({"test": "single signs", "items": len(test_s), "accuracy": correct / max(1, len(test_s))})

    # ---- test 3: real recorded phrases
    if config.PHRASES_CSV.exists() and Path(config.LM_PHRASES).exists():
        phrases = {r.phrase_id.upper(): r.signs.lower().split() for r in pd.read_csv(config.PHRASES_CSV).itertuples()}
        pw, n, seen = [], 0, False
        for f in sorted(Path(config.LM_PHRASES).glob("*.npz")):
            try:
                meta = naming.parse(f)
            except ValueError:
                continue
            true = phrases.get(meta["label"].upper())
            if true is None or any(s not in signs for s in true):
                continue
            if exclude and meta["signer"] not in exclude:
                continue
            seen |= meta["signer"] not in exclude
            arrays = load_npz(f)
            a, b = active_range(arrays)
            pred = [d["sign"] for d in decode(model.frame_probs(frame_features(arrays, args.features)[a:b]),
                                               signs, min_conf=args.min_conf) if d["accepted"]]
            pw.append(word_error_rate(pred, true))
            n += 1
            print(f"  {f.name}: said {' '.join(true):35s} -> read {' '.join(pred) or '(nothing)'}")
        if n:
            rows.append({"test": "REAL recorded phrases" + (" (signer seen in training)" if seen else ""),
                         "items": n, "WER": float(np.mean(pw))})

    res = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    tag = ("_without_" + "_".join(sorted(exclude))) if exclude else ""
    res.to_csv(config.RESULTS / f"continuous_model_eval{tag}.csv", index=False)
    print("\nResults (WER: lower is better; accuracy: higher is better)")
    print(res.round(3).to_string(index=False))

    config.MODELS.mkdir(exist_ok=True)
    path = config.MODELS / f"continuous{tag}.pt"
    model.save(path)
    print(f"\nSaved {path}")
    print(f"Run it:  python live_continuous.py --model {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
