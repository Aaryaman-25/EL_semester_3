"""
Live continuous signing -> sentence, with the webcam.

How it works (pause-based segmentation, the same idea the paper tests):
  1. Every frame, MediaPipe finds your hands and shoulders.
  2. When your hands start MOVING, a new sign begins and frames are collected.
  3. When your hands STOP (or leave the picture) for a moment, the sign has ended.
  4. That one sign is classified by the trained model and the word is added to the sentence.
So: sign, pause briefly, sign, pause... and the sentence builds up on screen.
This works for signers who pause between signs (like learners). Whether it still works for
fluent Deaf signers, who blend signs together, is exactly what our paper measures.

  python train_demo.py      (once, and again after recording new clips)
  python live_sentence.py
  python live_sentence.py --min-conf 0.4    (accept less certain guesses)

Unknown signs: the demo says NOT IDENTIFIED instead of guessing when (a) the model thinks it saw
"nothing" (needs 'nothing' clips: see record_clips.py), or (b) it is unsure: confidence below
--min-conf, or the best guess only narrowly beats the 2nd (--min-margin).
  python live_sentence.py --start 0.05 --stop 0.02   (tune if signs aren't detected / are cut)

Keys: C = clear sentence, U = undo last word, Q = quit.
The speed number on screen helps tuning: it should be clearly above --start while you sign,
and below --stop when your hands are still.
"""
import argparse
from collections import deque

import cv2
import numpy as np

import config
from isl.extract import frame_landmarks, make_holistic
from isl.features import frame_features, pad_or_trim
from isl.models import BiLSTMClassifier

KEYS = ("pose", "left_hand", "right_hand", "face")
L_SHOULDER, R_SHOULDER, WRIST = 11, 12, 0

ENGLISH = {"hello": "hello", "thank-you": "thank you", "good-morning": "good morning",
           "good-night": "good night", "how-are-you": "how are you?", "alright": "alright",
           "i": "I", "you": "you", "we": "we", "they": "they"}


class SignSegmenter:
    """Cuts a stream of frames into single signs, using hand speed."""

    def __init__(self, start=0.035, stop=0.015, still_frames=8, min_frames=10,
                 max_frames=config.MAX_FRAMES, pre_frames=5):
        self.start, self.stop, self.still_frames = start, stop, still_frames
        self.min_frames, self.max_frames = min_frames, max_frames
        self.pre = deque(maxlen=pre_frames)       # a few frames from just before the movement started
        self.buffer, self.signing, self.still = [], False, 0
        self.history = deque(maxlen=6)            # wrist positions of the last 6 frames
        self.speed = 0.0

    def _hand_speed(self, lm):
        ls, rs = lm["pose"][L_SHOULDER, :2], lm["pose"][R_SHOULDER, :2]
        if np.isnan(ls).any() or np.isnan(rs).any():
            return None, False
        centre, width = (ls + rs) / 2, max(np.linalg.norm(ls - rs), 1e-6)
        pos = []
        for side in ("left_hand", "right_hand"):
            w = lm[side][WRIST, :2]
            pos.append(None if np.isnan(w).any() else (w - centre) / width)
        present = any(p is not None for p in pos)
        self.history.append(pos)
        # distance moved over the last 5 frames, divided by 5. Random tracking jitter cancels out
        # over 5 frames; a real movement adds up. (A 1-frame difference is mostly jitter.)
        raw = 0.0
        if len(self.history) == self.history.maxlen:
            for p, q in zip(pos, self.history[0]):
                if p is not None and q is not None:
                    raw = max(raw, float(np.linalg.norm(p - q)) / (self.history.maxlen - 1))
        return raw, present

    def update(self, lm):
        """Feed one frame. Returns a finished sign (list of frames) or None."""
        raw, present = self._hand_speed(lm)
        if raw is not None:
            self.speed = 0.5 * self.speed + 0.5 * raw          # smooth out jitter
        if not self.signing:
            self.pre.append(lm)
            if present and self.speed > self.start:
                self.signing, self.still = True, 0
                self.buffer = list(self.pre)
            return None
        self.buffer.append(lm)
        self.still = self.still + 1 if (not present or self.speed < self.stop) else 0
        if self.still >= self.still_frames or len(self.buffer) >= self.max_frames:
            segment = self.buffer[:len(self.buffer) - self.still + 2]   # keep a little of the ending
            self.buffer, self.signing, self.still = [], False, 0
            self.pre.clear()
            return segment if len(segment) >= self.min_frames else None
        return None


def classify(model, signs, feature_set, frames):
    arrays = {k: np.stack([f[k] for f in frames]) for k in KEYS}
    x, length = pad_or_trim(frame_features(arrays, feature_set))
    prob = model.predict_proba(x[None], np.array([length]))[0]
    order = np.argsort(prob)[::-1]
    return [(signs[i], float(prob[i])) for i in order[:2]]


def sentence_text(words):
    text = " ".join(ENGLISH.get(w, w.replace("-", " ")) for w in words)
    return text[:1].upper() + text[1:] if text else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a video file instead of the webcam")
    ap.add_argument("--model", default=str(config.MODELS / "final.pt"))
    ap.add_argument("--min-conf", type=float, default=0.6, help="lowest confidence accepted")
    ap.add_argument("--min-margin", type=float, default=0.2,
                    help="best guess must beat the 2nd guess by at least this much")
    ap.add_argument("--start", type=float, default=0.035, help="hand speed that starts a sign")
    ap.add_argument("--stop", type=float, default=0.015, help="hand speed counted as still")
    ap.add_argument("--still-frames", type=int, default=8, help="still frames that end a sign (8 = ~0.27 s)")
    args = ap.parse_args()

    model, signs, feature_set = BiLSTMClassifier.load(args.model)
    seg = SignSegmenter(args.start, args.stop, args.still_frames)
    holistic = make_holistic()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Allow camera access for Terminal, or try --camera 1")

    words, last, rejected = [], "sign something...", False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = frame_landmarks(holistic, frame)         # landmarks from the original (unmirrored) frame
        segment = seg.update(lm)
        if segment:
            top = classify(model, signs, feature_set, segment)
            (best, conf), (second, conf2) = top[0], top[1] if len(top) > 1 else ("", 0.0)
            # A sign is only accepted if the model is confident AND clearly prefers it over the
            # 2nd choice. "nothing" = the model recognised a non-sign movement.
            if best == "nothing":
                last, rejected = "NOT IDENTIFIED (no known sign)", True
            elif conf < args.min_conf or conf - conf2 < args.min_margin:
                last, rejected = f"NOT IDENTIFIED (unsure: {best} {conf:.0%} / {second} {conf2:.0%})", True
            else:
                words.append(best)
                last, rejected = f"{best} ({conf:.0%})   2nd: {second} ({conf2:.0%})", False
            print(last)

        view = frame if args.video else cv2.flip(frame, 1)
        h, w = view.shape[:2]
        for side in ("left_hand", "right_hand"):
            for p in lm[side]:
                if not np.isnan(p[0]):
                    x = p[0] if args.video else 1 - p[0]
                    cv2.circle(view, (int(x * w), int(p[1] * h)), 3, (0, 220, 0), -1)
        state = "SIGNING" if seg.signing else "waiting"
        colour = (0, 0, 255) if seg.signing else (200, 200, 200)
        cv2.rectangle(view, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(view, f"{state}   speed {seg.speed:.3f}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        cv2.putText(view, f"last: {last}", (15, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (60, 60, 255) if rejected else (255, 255, 255), 2 if rejected else 1)
        cv2.rectangle(view, (0, h - 60), (w, h), (0, 0, 0), -1)
        cv2.putText(view, sentence_text(words) or "(sentence appears here)", (15, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow("ISL live sentence (C clear, U undo, Q quit)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            words, last, rejected = [], "cleared", False
        if key == ord("u") and words:
            words.pop()

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print("Sentence:", sentence_text(words))


if __name__ == "__main__":
    main()