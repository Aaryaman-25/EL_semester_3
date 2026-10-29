"""
Records REAL continuous phrases with the webcam, for TESTING the continuous model.

  python record_phrases.py --signer L2 --reps 2

Sign the whole phrase in one smooth go, the way you'd naturally sign it. Don't pause on purpose
between signs (and don't rush on purpose either).
Keys: SPACE = record next phrase, R = redo the last one, Q = quit.

Phrases use only the 6 greeting signs and are added to data/phrases.csv as G01-G08 if missing.
Videos go to data/videos/phrases/ as e.g. L2_G01_01.mp4. Afterwards run:
  python extract_landmarks.py --kind phrases
  python train_continuous.py --exclude L2      (tests on these real phrases)
"""
import argparse
import csv
import random
import time

import cv2

import config

PHRASES = {
    "G01": "hello how-are-you",
    "G02": "good-morning how-are-you",
    "G03": "hello thank-you",
    "G04": "how-are-you alright",
    "G05": "alright thank-you",
    "G06": "good-night thank-you",
    "G07": "hello good-morning how-are-you",
    "G08": "thank-you good-night",
}


def ensure_phrases_csv():
    existing = {}
    if config.PHRASES_CSV.exists():
        with open(config.PHRASES_CSV, newline="") as f:
            existing = {r["phrase_id"].upper(): r["signs"] for r in csv.DictReader(f)}
    missing = {k: v for k, v in PHRASES.items() if k not in existing}
    if missing:
        config.PHRASES_CSV.parent.mkdir(parents=True, exist_ok=True)
        new_file = not config.PHRASES_CSV.exists()
        with open(config.PHRASES_CSV, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["phrase_id", "signs"])
            for k, v in missing.items():
                w.writerow([k, v])
        print(f"Added {len(missing)} phrases to {config.PHRASES_CSV}")


def next_number(signer, pid):
    nums = [int(p.stem.split("_")[-1]) for p in config.VIDEO_PHRASES.glob(f"{signer}_{pid}_*.*")
            if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def show(cap, lines, color=(255, 255, 255)):
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera stopped working.")
    view = cv2.flip(frame, 1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 40 + 38 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (15, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow("Record phrases", view)
    return frame, cv2.waitKey(1) & 0xFF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="e.g. L2")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=6.0, help="length of each recording")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    signer = args.signer.upper()
    if signer[0] not in ("L", "D") or not signer[1:].isdigit():
        raise SystemExit("--signer must look like L1, L2, ... or D1, D2, ...")

    ensure_phrases_csv()
    config.VIDEO_PHRASES.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Allow camera access for Terminal, or try --camera 1")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 5 < fps < 120 else 30

    queue = []
    for _ in range(args.reps):
        ids = list(PHRASES)
        random.shuffle(ids)
        queue += ids

    i, last = 0, None
    while i < len(queue):
        pid = queue[i]
        words = PHRASES[pid].upper().replace(" ", "  +  ")
        _, key = show(cap, [f"Phrase {i + 1}/{len(queue)}:  {words}",
                            "SPACE = record   R = redo last   Q = quit"])
        if key == ord("q"):
            break
        if key == ord("r") and last is not None:
            last.unlink(missing_ok=True)
            print(f"  deleted {last.name}, record it again")
            i, last = i - 1, None
            continue
        if key != ord(" "):
            continue
        for n in (3, 2, 1):
            t = time.time()
            while time.time() - t < 0.6:
                show(cap, [f"{words}", f"starting in {n}... hands at rest"], (0, 255, 255))
        path = config.VIDEO_PHRASES / f"{signer}_{pid}_{next_number(signer, pid):02d}.mp4"
        frame, _ = show(cap, ["RECORDING"], (0, 0, 255))
        h, w = frame.shape[:2]
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        t0 = time.time()
        while time.time() - t0 < args.seconds:
            frame, _ = show(cap, [f"RECORDING  {args.seconds - (time.time() - t0):.1f}s", words], (0, 0, 255))
            out.write(frame)
        out.release()
        print(f"  saved {path.name}")
        last, i = path, i + 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Next: python extract_landmarks.py --kind phrases   then   "
          f"python train_continuous.py --exclude {signer}")


if __name__ == "__main__":
    main()
