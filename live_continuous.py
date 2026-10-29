"""
Live CONTINUOUS signing -> sentence, with the webcam. No pauses needed between signs.

  python train_continuous.py               (once, creates models/continuous.pt)
  python live_continuous.py
  python live_continuous.py --model models/continuous_without_L2.pt   # test yourself as a new user
  python live_continuous.py --video data/videos/phrases/L2_G01_01.mp4  # run on a recorded phrase

How it works:
  The last 5 seconds of frames are kept. A few times a second the continuous model labels every one
  of those frames ("part of HELLO", "part of THANK-YOU", "transition"). When a sign has clearly ended
  (a few frames of something else follow it), its word is added to the sentence, once.
  If the model saw a sign-like movement but isn't confident, it shows NOT IDENTIFIED instead.

Keys: C = clear sentence, U = undo last word, Q = quit.
Tuning: --min-conf (default 0.6): lower = accepts more words, higher = more NOT IDENTIFIED.
        --min-run  (default 6 frames): shortest movement counted as a sign.
"""
import argparse
from collections import deque

import cv2
import numpy as np

import config
from isl.extract import frame_landmarks, make_holistic
from isl.features import frame_features
from isl.tagger import FrameTagger, decode

KEYS = ("pose", "left_hand", "right_hand", "face")
ENGLISH = {"hello": "hello", "thank-you": "thank you", "good-morning": "good morning",
           "good-night": "good night", "how-are-you": "how are you?", "alright": "alright",
           "i": "I", "you": "you", "we": "we", "they": "they"}


def sentence_text(words):
    text = " ".join(ENGLISH.get(w, w.replace("-", " ")) for w in words)
    return text[:1].upper() + text[1:] if text else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.MODELS / "continuous.pt"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a video file instead of the webcam")
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--min-run", type=int, default=6)
    ap.add_argument("--window", type=int, default=150, help="frames kept (150 = 5 s)")
    ap.add_argument("--lag", type=int, default=8, help="frames after a sign before it is accepted")
    ap.add_argument("--every", type=int, default=3, help="run the model every N frames")
    ap.add_argument("--no-window", action="store_true", help="no display (for testing)")
    args = ap.parse_args()

    model = FrameTagger.load(args.model)
    holistic = make_holistic()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Allow camera access for Terminal, or try --camera 1")

    buf = deque(maxlen=args.window)
    seen = 0                      # total frames so far
    done_until = -1               # frame number where the last accepted/rejected sign ended
    words, last, rejected, now = [], "sign continuously...", False, ""
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = frame_landmarks(holistic, frame)          # from the original (unmirrored) frame
        buf.append(lm)
        seen += 1
        start = seen - len(buf)                        # frame number of buf[0]

        if seen % args.every == 0 and len(buf) >= 20:
            arrays = {k: np.stack([b[k] for b in buf]) for k in KEYS}
            probs = model.frame_probs(frame_features(arrays, model.feature_set))
            tail = probs[-5:].mean(0)
            now = model.signs[tail.argmax() - 1] if tail.argmax() > 0 and tail.max() > 0.5 else ""
            for d in decode(probs, model.signs, min_run=args.min_run, min_conf=args.min_conf):
                g_start, g_end = start + d["start"], start + d["end"]
                finished = d["end"] <= len(buf) - args.lag
                if finished and g_start >= done_until - 2:
                    if d["accepted"]:
                        words.append(d["sign"])
                        last, rejected = f"{d['sign']} ({d['conf']:.0%})", False
                    else:
                        last, rejected = f"NOT IDENTIFIED (maybe {d['sign']}, {d['conf']:.0%})", True
                    done_until = g_end
                    print(last)

        if args.no_window:
            continue
        view = frame if args.video else cv2.flip(frame, 1)
        h, w = view.shape[:2]
        for side in ("left_hand", "right_hand"):
            for p in lm[side]:
                if not np.isnan(p[0]):
                    x = p[0] if args.video else 1 - p[0]
                    cv2.circle(view, (int(x * w), int(p[1] * h)), 3, (0, 220, 0), -1)
        cv2.rectangle(view, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(view, f"seeing: {now or '-'}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(view, f"last: {last}", (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (60, 60, 255) if rejected else (255, 255, 255), 2 if rejected else 1)
        cv2.rectangle(view, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(view, sentence_text(words) or "(sentence appears here)", (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("ISL continuous (C clear, U undo, Q quit)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            words, last, rejected = [], "cleared", False
        if key == ord("u") and words:
            words.pop()

    # a video file may end right after the last sign: accept any sign still waiting
    if args.video and len(buf) >= 20:
        start = seen - len(buf)
        arrays = {k: np.stack([b[k] for b in buf]) for k in KEYS}
        probs = model.frame_probs(frame_features(arrays, model.feature_set))
        for d in decode(probs, model.signs, min_run=args.min_run, min_conf=args.min_conf):
            if start + d["start"] >= done_until - 2 and d["accepted"]:
                words.append(d["sign"])
    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print("Sentence:", sentence_text(words))


if __name__ == "__main__":
    main()
