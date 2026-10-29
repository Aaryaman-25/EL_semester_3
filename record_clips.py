"""
Records sign clips with the webcam and saves them with the right project names.

  python record_clips.py --signer L1 --reps 3
  python record_clips.py --signer L2 --reps 3 --signs hello thank-you alright

For each clip: press SPACE, wait for the countdown, sign ONCE, return hands to rest.
Signs are asked in a shuffled order each round (not the same sign many times in a row).
Keys: SPACE = record next clip, R = redo the last clip, Q = quit (clips already saved are kept).

Clips go to data/videos/isolated/ as e.g. L1_hello_01.mp4 (numbering continues if files exist).

"nothing" clips (for the demo's "not identified" answer):
  python record_clips.py --signer L1 --signs nothing --reps 15
  Do a DIFFERENT non-sign movement each time: scratch your head, wave, fix your hair, stretch,
  point somewhere, cross your arms, sign a word we don't use, etc.
  These go to data/videos/demo/, which the paper's experiments never read.
The saved video is NOT mirrored (same as recordings from a phone); only the preview is mirrored.
"""
import argparse
import random
import time
from pathlib import Path

import cv2

import config

DEFAULT_SIGNS = ["hello", "thank-you", "good-morning", "good-night", "how-are-you", "alright"]
VIDEO_DEMO = config.DATA / "videos" / "demo"          # "nothing" clips live here, away from the experiments


def folder_for(sign):
    return VIDEO_DEMO if sign == "nothing" else config.VIDEO_ISOLATED


def next_number(signer, sign):
    existing = list(folder_for(sign).glob(f"{signer}_{sign}_*.*"))
    nums = [int(p.stem.split("_")[-1]) for p in existing if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def show(cap, lines, color=(255, 255, 255), wait=1):
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera stopped working.")
    view = cv2.flip(frame, 1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 40 + 38 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (15, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    cv2.imshow("Record clips", view)
    return frame, cv2.waitKey(wait) & 0xFF


def record(cap, path, seconds, fps):
    frame, _ = show(cap, ["RECORDING..."], (0, 0, 255))
    h, w = frame.shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t0 = time.time()
    while time.time() - t0 < seconds:
        frame, _ = show(cap, [f"RECORDING  {seconds - (time.time() - t0):.1f}s"], (0, 0, 255))
        out.write(frame)
    out.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="e.g. L1 (learner) or D1 (Deaf signer)")
    ap.add_argument("--signs", nargs="+", default=DEFAULT_SIGNS)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=4.0, help="length of each clip")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    signer = args.signer.upper()
    if not signer[0] in ("L", "D") or not signer[1:].isdigit():
        raise SystemExit("--signer must look like L1, L2, ... or D1, D2, ...")

    config.VIDEO_ISOLATED.mkdir(parents=True, exist_ok=True)
    VIDEO_DEMO.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Allow camera access for Terminal, or try --camera 1")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 5 < fps < 120 else 30

    queue = []
    for _ in range(args.reps):
        rnd = list(args.signs)
        random.shuffle(rnd)
        queue += rnd

    i, last = 0, None
    while i < len(queue):
        sign = queue[i]
        what = "any NON-sign movement (vary it!)" if sign == "nothing" else f"next sign: {sign.upper()}"
        _, key = show(cap, [f"Clip {i + 1}/{len(queue)}   {what}",
                            "SPACE = record    R = redo last    Q = quit"])
        if key == ord("q"):
            break
        if key == ord("r") and last is not None:
            last.unlink(missing_ok=True)
            print(f"  deleted {last.name}, record it again")
            i -= 1
            last = None
            continue
        if key != ord(" "):
            continue
        for n in (3, 2, 1):                       # countdown with hands at rest
            t = time.time()
            while time.time() - t < 0.6:
                show(cap, [f"{sign.upper()}   starting in {n}...", "hands at rest"], (0, 255, 255))
        path = folder_for(sign) / f"{signer}_{sign}_{next_number(signer, sign):02d}.mp4"
        record(cap, path, args.seconds, fps)
        print(f"  saved {path.name}")
        last = path
        i += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Done. Next: python extract_landmarks.py   then   python train_demo.py")


if __name__ == "__main__":
    main()