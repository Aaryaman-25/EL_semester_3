"""
Runs MediaPipe on every recorded video and saves the landmarks.

  python extract_landmarks.py                 # both isolated and phrase videos
  python extract_landmarks.py --kind isolated
  python extract_landmarks.py --redo          # re-extract even if a .npz already exists

Put videos in data/videos/isolated/ and data/videos/phrases/ first (see README for file names).
It also writes results/extraction_quality.csv. Re-record any clip flagged LOW: if MediaPipe can't see
the hands, the model can't learn from that clip.
"""
import argparse
from pathlib import Path

import pandas as pd

import config
from isl import naming
from isl.data import save_npz
from isl.extract import detection_rates, extract_video, make_holistic

VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["isolated", "phrases", "both"], default="both")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--min-hand-rate", type=float, default=0.7,
                    help="flag clips where hands are found in less than this fraction of frames")
    args = ap.parse_args()

    jobs = []
    if args.kind in ("isolated", "both"):
        jobs.append((config.VIDEO_ISOLATED, config.LM_ISOLATED))
    if args.kind in ("phrases", "both"):
        jobs.append((config.VIDEO_PHRASES, config.LM_PHRASES))

    rows = []
    holistic = make_holistic()
    for vdir, odir in jobs:
        videos = sorted(p for p in Path(vdir).glob("*") if p.suffix.lower() in VIDEO_TYPES)
        print(f"{vdir}: {len(videos)} videos")
        for i, v in enumerate(videos, 1):
            try:
                naming.parse(v)
            except ValueError as e:
                print(f"  SKIP {e}")
                continue
            out = Path(odir) / (v.stem + ".npz")
            if out.exists() and not args.redo:
                continue
            try:
                arrays = extract_video(v, holistic)
            except IOError as e:
                print(f"  ERROR {e}")
                continue
            save_npz(out, arrays)
            q = detection_rates(arrays)
            flag = "LOW" if q["any_hand"] < args.min_hand_rate or q["pose"] < 0.9 else "ok"
            rows.append({"video": v.name, "frames_at_30fps": len(arrays["pose"]), "source_fps": float(arrays["source_fps"]),
                         **{f"{k}_rate": round(x, 3) for k, x in q.items()}, "quality": flag})
            print(f"  [{i}/{len(videos)}] {v.name}: {len(arrays['pose'])} frames, "
                  f"hands found in {q['any_hand']:.0%} of frames  {flag}")
    holistic.close()

    if rows:
        config.RESULTS.mkdir(exist_ok=True)
        q = pd.DataFrame(rows)
        path = config.RESULTS / "extraction_quality.csv"
        if path.exists():
            q = pd.concat([pd.read_csv(path), q]).drop_duplicates("video", keep="last")
        q.to_csv(path, index=False)
        bad = q[q.quality == "LOW"]
        print(f"\nQuality report: {path}  ({len(bad)} clips flagged LOW)")
        if len(bad):
            print(bad[["video", "any_hand_rate", "pose_rate"]].to_string(index=False))
    else:
        print("Nothing new to extract.")


if __name__ == "__main__":
    main()
