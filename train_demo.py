"""
Trains the model used by the live demos (live_sentence.py, live_demo.py), INCLUDING the
"nothing" (no-sign) clips, so the demo can answer "not identified".

  python train_demo.py

Uses:
  data/landmarks/isolated/   all sign clips: INCLUDE Deaf students + your webcam clips
  data/videos/demo/          "nothing" clips recorded with:  python record_clips.py --signer L1 --signs nothing
The demo folder is NEVER read by the paper's experiments (run_experiments.py, run_continuous.py),
so the "nothing" class can't change your research results.

Saves models/final.pt (the file the live demos load).
"""
import argparse
from pathlib import Path

import numpy as np

import config
from isl.data import Dataset, save_npz
from isl.extract import extract_video, make_holistic
from isl.models import BiLSTMClassifier

VIDEO_DEMO = config.DATA / "videos" / "demo"
LM_DEMO = config.DATA / "landmarks" / "demo"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi"}


def extract_demo_videos():
    """Turn any new videos in data/videos/demo/ into landmark files."""
    if not VIDEO_DEMO.exists():
        return
    todo = [v for v in sorted(VIDEO_DEMO.iterdir())
            if v.suffix.lower() in VIDEO_EXT and not (LM_DEMO / (v.stem + ".npz")).exists()]
    if not todo:
        return
    print(f"Extracting landmarks from {len(todo)} new demo clips...")
    holistic = make_holistic()
    for v in todo:
        save_npz(LM_DEMO / (v.stem + ".npz"), extract_video(v, holistic))
        print(f"  {v.name}")
    holistic.close()


def merge(a, b):
    """Combine two Datasets that may have different sign lists."""
    signs = sorted(set(a.signs) | set(b.signs))
    X = np.concatenate([a.X, b.X])
    lengths = np.concatenate([a.lengths, b.lengths])
    y = np.array([signs.index(a.signs[i]) for i in a.y] + [signs.index(b.signs[i]) for i in b.y])
    return X, lengths, y, signs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--no-speed-aug", action="store_true",
                    help="turn OFF speed augmentation (on by default for the demo)")
    args = ap.parse_args()

    extract_demo_videos()
    main_ds = Dataset(args.features)
    print(main_ds.summary())
    has_demo = LM_DEMO.exists() and any(LM_DEMO.glob("*.npz"))
    if has_demo:
        demo_ds = Dataset(args.features, folder=LM_DEMO)
        X, lengths, y, signs = merge(main_ds, demo_ds)
        print(f"+ {len(demo_ds.X)} demo clips ({', '.join(demo_ds.signs)})")
    else:
        X, lengths, y, signs = main_ds.X, main_ds.lengths, main_ds.y, main_ds.signs
        print("No 'nothing' clips yet: the demo can still reject unsure guesses, but not random movements.")

    counts = {s: int(np.sum(y == i)) for i, s in enumerate(signs)}
    print("Clips per class:", counts)
    # Speed augmentation: during training, clips are randomly played 0.7x-1.3x as fast, so the model
    # learns that the same sign can be signed faster or slower. Helps with new users, who all sign at
    # their own speed. (Position, body size and camera distance are already removed by normalisation.)
    speed_aug = not args.no_speed_aug
    print(f"Speed augmentation: {'on' if speed_aug else 'off'}")
    model = BiLSTMClassifier(len(signs), epochs=args.epochs, speed_aug=speed_aug).fit(X, lengths, y)
    config.MODELS.mkdir(exist_ok=True)
    path = config.MODELS / "final.pt"
    model.save(path, signs, args.features)
    print(f"Saved {path} ({len(X)} clips, {len(signs)} classes)")


if __name__ == "__main__":
    main()