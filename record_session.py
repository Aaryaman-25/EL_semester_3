"""
One recording session for the whole team, then prepares the data.

Default plan (change with the options below):
  1. L1 re-records THANK-YOU  (5 times)   - old L1 thank-you clips are moved to a backup folder
  2. L3 re-records THANK-YOU  (5 times)   - same
  3. L4 (new learner) records all 6 signs (3 times each, shuffled) + 10 'nothing' movements
  4. Landmarks are extracted automatically for everything just recorded

  python record_session.py
  python record_session.py --redo-signers L1 L3 --redo-signs thank-you hello --new-signer L4
  python record_session.py --new-signer ""          # only re-record, no new learner

Keys during recording:
  SPACE = record next clip    R = redo last clip    N = skip to next person    Q = quit
Each clip: countdown with hands at rest -> sign ONCE -> hands back to rest.
For 'nothing' clips: do a DIFFERENT non-sign movement each time (scratch head, wave, stretch, ...).

Afterwards:
  python train_continuous.py --exclude L2
  python check_signs.py --model models/continuous_without_L2.pt --signer L2
"""
import argparse
import random
import shutil
import subprocess
import sys
import time

import cv2

import config
from isl.data import save_npz
from isl.extract import extract_video, make_holistic

SIGNS = ["hello", "thank-you", "good-morning", "good-night", "how-are-you", "alright"]
VIDEO_DEMO = config.DATA / "videos" / "demo"
LM_DEMO = config.DATA / "landmarks" / "demo"
BACKUP = config.DATA / "videos" / "old_clips"
ARCHIVED_LOG = BACKUP / "archived.txt"


# ------------------------------------------------------------------ files
def folder_for(sign):
    return VIDEO_DEMO if sign == "nothing" else config.VIDEO_ISOLATED


def next_number(signer, sign):
    nums = [int(p.stem.split("_")[-1]) for p in folder_for(sign).glob(f"{signer}_{sign}_*.*")
            if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def archive_old(signer, sign):
    """Move a learner's old clips of one sign to data/videos/old_clips/ (once; never twice)."""
    BACKUP.mkdir(parents=True, exist_ok=True)
    done = set(ARCHIVED_LOG.read_text().split()) if ARCHIVED_LOG.exists() else set()
    key = f"{signer}_{sign}"
    if key in done:
        return 0
    moved = 0
    for v in config.VIDEO_ISOLATED.glob(f"{key}_*.*"):
        shutil.move(str(v), BACKUP / v.name)
        moved += 1
    for lm in config.LM_ISOLATED.glob(f"{key}_*.npz"):    # their landmark files would be stale
        lm.unlink()
    with open(ARCHIVED_LOG, "a") as f:
        f.write(key + "\n")
    return moved


# ------------------------------------------------------------------ camera
def show(cap, lines, color=(255, 255, 255)):
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera stopped working.")
    view = cv2.flip(frame, 1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 40 + 38 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        cv2.putText(view, text, (15, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.imshow("Recording session", view)
    return frame, cv2.waitKey(1) & 0xFF


def record(cap, path, seconds, fps, label):
    frame, _ = show(cap, ["RECORDING"], (0, 0, 255))
    h, w = frame.shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    t0 = time.time()
    while time.time() - t0 < seconds:
        frame, _ = show(cap, [f"RECORDING  {seconds - (time.time() - t0):.1f}s", label], (0, 0, 255))
        out.write(frame)
    out.release()


def run_block(cap, fps, signer, queue, seconds, saved):
    """Record one person's list of signs. Returns False if the user pressed Q."""
    while True:                                       # hand-over screen
        _, key = show(cap, [f"Next person: {signer}  ({len(queue)} clips)", "Press SPACE when ready"],
                      (0, 255, 255))
        if key == ord(" "):
            break
        if key == ord("q"):
            return False
    i, last = 0, None
    while i < len(queue):
        sign = queue[i]
        what = "any NON-sign movement (vary it!)" if sign == "nothing" else sign.upper()
        _, key = show(cap, [f"{signer}  clip {i + 1}/{len(queue)}:  {what}",
                            "SPACE record  R redo  N next person  Q quit"])
        if key == ord("q"):
            return False
        if key == ord("n"):
            return True
        if key == ord("r") and last is not None:
            last.unlink(missing_ok=True)
            saved.remove(last)
            print(f"  deleted {last.name}, record it again")
            i, last = i - 1, None
            continue
        if key != ord(" "):
            continue
        for n in (3, 2, 1):
            t = time.time()
            while time.time() - t < 0.6:
                show(cap, [f"{what}", f"starting in {n}... hands at rest"], (0, 255, 255))
        folder_for(sign).mkdir(parents=True, exist_ok=True)
        path = folder_for(sign) / f"{signer}_{sign}_{next_number(signer, sign):02d}.mp4"
        record(cap, path, seconds, fps, what)
        print(f"  saved {path.name}")
        saved.append(path)
        last, i = path, i + 1
    return True


def shuffled_rounds(signs, reps):
    out = []
    for _ in range(reps):
        r = list(signs)
        random.shuffle(r)
        out += r
    return out


# ------------------------------------------------------------------ after recording
def extract(saved):
    """Landmarks for the new clips: sign clips via extract_landmarks.py, 'nothing' clips here."""
    if any(p.parent == config.VIDEO_ISOLATED for p in saved):
        print("\nExtracting landmarks for the new sign clips...")
        subprocess.run([sys.executable, "extract_landmarks.py", "--kind", "isolated"], cwd=config.ROOT)
    demo = [p for p in saved if p.parent == VIDEO_DEMO]
    if demo:
        print(f"Extracting landmarks for {len(demo)} 'nothing' clips...")
        holistic = make_holistic()
        for p in demo:
            save_npz(LM_DEMO / (p.stem + ".npz"), extract_video(p, holistic))
        holistic.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo-signers", nargs="*", default=["L1", "L3"])
    ap.add_argument("--redo-signs", nargs="*", default=["thank-you"])
    ap.add_argument("--redo-reps", type=int, default=5)
    ap.add_argument("--new-signer", default="L4", help='new learner ID, or "" for none')
    ap.add_argument("--new-reps", type=int, default=3)
    ap.add_argument("--nothing", type=int, default=10, help="'nothing' clips for the new learner")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    plan = []
    for s in args.redo_signers:
        plan.append((s.upper(), shuffled_rounds(args.redo_signs, args.redo_reps), True))
    if args.new_signer:
        q = shuffled_rounds(SIGNS, args.new_reps) + ["nothing"] * args.nothing
        plan.append((args.new_signer.upper(), q, False))
    for signer, _, _ in plan:
        if signer[0] not in ("L", "D") or not signer[1:].isdigit():
            raise SystemExit(f"Signer IDs must look like L1, L2, ... (got {signer})")

    print("Plan:")
    for signer, q, redo in plan:
        print(f"  {signer}: {len(q)} clips" + (f" (re-recording {', '.join(args.redo_signs)})" if redo else ""))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Allow camera access for Terminal, or try --camera 1")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 5 < fps < 120 else 30

    saved = []
    for signer, queue, redo in plan:
        if redo:
            for sign in args.redo_signs:
                n = archive_old(signer, sign)
                if n:
                    print(f"  moved {n} old {signer} {sign} clips to {BACKUP}")
        if not run_block(cap, fps, signer, queue, args.seconds, saved):
            break
    cap.release()
    cv2.destroyAllWindows()

    print(f"\nRecorded {len(saved)} clips.")
    if saved:
        extract(saved)
    print("\nNext:\n  python train_continuous.py --exclude L2\n"
          "  python check_signs.py --model models/continuous_without_L2.pt --signer L2")


if __name__ == "__main__":
    main()
