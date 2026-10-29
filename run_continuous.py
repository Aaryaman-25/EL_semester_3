"""
Continuous-signing experiments (Exp 2 and Exp 3) on the phrase clips.

For each phrase clip:
  * Exp 3: find sign boundaries from hand speed and score them against the hand-marked boundaries
           (two modes: 'auto' decides how many boundaries; 'oracle' is told how many signs there are)
  * Exp 2: recognise the sign sequence (segment-then-classify, and sliding window) and compute WER

Fairness rule: the isolated model never sees the person whose phrase it is reading.
  learner phrases -> model trained on the OTHER learners
  Deaf phrases    -> model trained on ALL learners

  python run_continuous.py
  python run_continuous.py --quick
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
from isl import naming
from isl.continuous import (boundary_scores, detect_boundaries, hand_speed, prf,
                            segment_and_classify, sliding_window, true_boundaries, word_error_rate)
from isl.data import Dataset, load_npz
from isl.features import active_range
from isl.models import BiLSTMClassifier
from run_experiments import SYNTHETIC_WARNING


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    epochs = 4 if args.quick else args.epochs

    phrases = pd.read_csv(config.PHRASES_CSV)
    phrase_signs = {r.phrase_id.upper(): r.signs.lower().split() for r in phrases.itertuples()}
    ann = pd.read_csv(config.ANNOTATIONS_CSV) if config.ANNOTATIONS_CSV.exists() else pd.DataFrame()
    files = sorted(Path(config.LM_PHRASES).glob("*.npz"))
    if not files:
        raise SystemExit(f"No phrase landmark files in {config.LM_PHRASES}")

    ds = Dataset(args.features)
    learners = ds.signers("learner")
    print(ds.summary())

    # one model per held-out learner, plus one trained on all learners (for Deaf phrases)
    models = {}
    for key in learners + ["ALL"]:
        train = ds.mask([s for s in learners if s != key])
        idx = np.flatnonzero(train)
        models[key] = BiLSTMClassifier(len(ds.signs), epochs=epochs, seed=args.seed).fit(
            ds.X[idx], ds.lengths[idx], ds.y[idx])
        print(f"  trained isolated model (excluding {key})")

    rows, synthetic = [], ds.any_synthetic
    for f in files:
        meta = naming.parse(f)
        arrays = load_npz(f)
        synthetic |= arrays["synthetic"]
        true_seq = phrase_signs.get(meta["label"].upper())
        if true_seq is None:
            print(f"  skipping {f.name}: phrase {meta['label']} not in phrases.csv")
            continue
        unknown = [s for s in true_seq if s not in ds.label_to_id]
        if unknown:
            print(f"  skipping {f.name}: signs {unknown} have no isolated training clips")
            continue
        model = models[meta["signer"]] if meta["group"] == "learner" else models["ALL"]
        active = active_range(arrays)
        speed = hand_speed(arrays)
        row = {"file": f.name, "signer": meta["signer"], "group": meta["group"],
               "n_signs": len(true_seq), "true": " ".join(true_seq)}

        spans = ann[ann.file == f.name] if not ann.empty else ann
        if len(spans):
            tb = true_boundaries(list(spans[["sign", "start_frame", "end_frame"]].itertuples(index=False)))
            for mode in ("auto", "oracle"):
                pb = detect_boundaries(speed, n_signs=len(true_seq) if mode == "oracle" else None,
                                       active=active)
                tp, n_pred, n_true = boundary_scores(pb, tb)
                row.update({f"{mode}_tp": tp, f"{mode}_npred": n_pred, f"{mode}_ntrue": n_true})
                if mode == "oracle":
                    pred = segment_and_classify(model, ds.signs, arrays, pb, active, args.features)
                    row["segment_pred"] = " ".join(pred)
                    row["segment_wer"] = word_error_rate(pred, true_seq)
            # upper bound: cutting at the TRUE boundaries shows the best this classifier could do
            pred = segment_and_classify(model, ds.signs, arrays, tb, active, args.features)
            row["truecut_wer"] = word_error_rate(pred, true_seq)

        pred = sliding_window(model, ds.signs, arrays, active, args.features)
        row["window_pred"] = " ".join(pred)
        row["window_wer"] = word_error_rate(pred, true_seq)
        rows.append(row)

    raw = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    raw.to_csv(config.RESULTS / "continuous_per_clip.csv", index=False)

    summary = []
    for g, d in raw.groupby("group"):
        s = {"group": g, "clips": len(d), "window_wer": d.window_wer.mean()}
        if "auto_tp" in d and d.auto_tp.notna().any():
            for mode in ("auto", "oracle"):
                p, r, f1 = prf(d[f"{mode}_tp"].sum(), d[f"{mode}_npred"].sum(), d[f"{mode}_ntrue"].sum())
                s.update({f"{mode}_boundary_P": p, f"{mode}_boundary_R": r, f"{mode}_boundary_F1": f1})
            s["segment_wer"] = d.segment_wer.mean()
            s["truecut_wer"] = d.truecut_wer.mean()
        summary.append(s)
    summary = pd.DataFrame(summary)
    summary.to_csv(config.RESULTS / "continuous_summary.csv", index=False)

    if synthetic:
        print(SYNTHETIC_WARNING)
    print(summary.round(3).T.to_string(header=False))
    print(f"\nSaved results/continuous_per_clip.csv and results/continuous_summary.csv")


if __name__ == "__main__":
    main()
