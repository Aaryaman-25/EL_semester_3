"""
Finds out WHY some signs are recognised badly. For every sign it reports:
  hands_found  - fraction of frames where MediaPipe found at least one hand (low = tracking problem,
                 often when the hand is near or in front of the face)
  face_overlap - fraction of hand-visible frames where the wrist is at face height (above the shoulders)
  seconds      - how long the sign lasts, and core_frames = how many frames of real movement
  correct      - how often the continuous model reads a single clip of it correctly
  read_as      - what it was read as when it was wrong ('-' = nothing detected)

  python check_signs.py --model models/continuous_without_L2.pt --signer L2   # only L2's clips
  python check_signs.py --model models/continuous.pt                          # everyone's clips
  python check_signs.py --model models/continuous.pt --signs hello thank-you  # only some signs
Also saves results/sign_check.csv
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import config
from isl import naming
from isl.data import load_npz
from isl.features import active_range, frame_features
from isl.tagger import FrameTagger, core_range, decode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODELS / "continuous.pt"))
    ap.add_argument("--signer", nargs="*", default=[], help="only these signers' clips, e.g. L2")
    ap.add_argument("--signs", nargs="*", default=[], help="only these signs")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--min-run", type=int, default=6)
    args = ap.parse_args()
    who = {s.upper() for s in args.signer}

    model = FrameTagger.load(args.model)
    stats = defaultdict(lambda: defaultdict(list))
    wrong = defaultdict(Counter)
    for f in sorted(Path(config.LM_ISOLATED).glob("*.npz")):
        try:
            m = naming.parse(f)
        except ValueError:
            continue
        if (who and m["signer"] not in who) or (args.signs and m["label"] not in args.signs):
            continue
        if m["label"] not in model.signs:
            continue
        arr = load_npz(f)
        a, b = active_range(arr)
        lh, rh = arr["left_hand"][a:b, 0], arr["right_hand"][a:b, 0]
        found = ~np.isnan(lh[:, 0]) | ~np.isnan(rh[:, 0])
        shoulder_y = np.nanmean(arr["pose"][a:b, [11, 12], 1], axis=1)
        wrist_y = np.fmin(lh[:, 1], rh[:, 1])                  # higher hand (smaller y = higher up)
        near_face = found & (wrist_y < shoulder_y)
        feats = frame_features(arr, model.feature_set)[a:b]
        ca, cb = core_range(feats)
        dets = [d["sign"] for d in decode(model.frame_probs(feats), model.signs,
                                          min_run=args.min_run, min_conf=args.min_conf) if d["accepted"]]
        ok = dets == [m["label"]]
        key = (m["label"], m["group"])
        s = stats[key]
        s["hands_found"].append(found.mean() if len(found) else 0)
        s["face_overlap"].append(near_face.sum() / max(found.sum(), 1))
        s["seconds"].append((b - a) / 30)
        s["core_frames"].append(cb - ca)
        s["correct"].append(ok)
        if not ok:
            wrong[key][" ".join(dets) or "-"] += 1

    if not stats:
        raise SystemExit("No matching clips found.")
    rows = []
    for (sign, group), s in sorted(stats.items()):
        rows.append({"sign": sign, "group": group, "clips": len(s["correct"]),
                     "hands_found": np.mean(s["hands_found"]), "face_overlap": np.mean(s["face_overlap"]),
                     "seconds": np.mean(s["seconds"]), "core_frames": np.mean(s["core_frames"]),
                     "correct": np.mean(s["correct"]),
                     "read_as": ", ".join(f"{k} x{v}" for k, v in wrong[(sign, group)].most_common(3))})
    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    df.to_csv(config.RESULTS / "sign_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    print("\nHow to read this:")
    print("  hands_found below ~0.85 -> MediaPipe loses the hands: improve light, avoid covering the face,")
    print("                             wear a top that contrasts with your skin")
    print("  core_frames below ~10   -> a very short sign: try --min-run 4 in live_continuous.py")
    print("  correct low but tracking fine -> the model mixes it up: record more clips of it (see read_as)")


if __name__ == "__main__":
    main()
