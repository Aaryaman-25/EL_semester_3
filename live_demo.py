"""
Live webcam demo for the Phase 2 review.

  python train_final.py      (once, to create models/final.pt)
  python live_demo.py
  python live_demo.py --camera 1      (if the wrong camera opens)

Sign in front of the camera. The last 3 seconds are classified a few times per second and the best guess
is shown on screen with its confidence. Press q to quit.
On macOS the first run asks for camera permission for Terminal (or VS Code): allow it, then run again.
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


def predict_buffer(model, signs, feature_set, buffer):
    """Classify the frames currently in the buffer. Returns (sign, confidence)."""
    arrays = {k: np.stack([b[k] for b in buffer]) for k in KEYS}
    x, length = pad_or_trim(frame_features(arrays, feature_set))
    prob = model.predict_proba(x[None], np.array([length]))[0]
    best = int(prob.argmax())
    return signs[best], float(prob[best])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", default=str(config.MODELS / "final.pt"))
    ap.add_argument("--min-conf", type=float, default=0.6)
    ap.add_argument("--video", help="play a recorded video instead of the webcam")
    args = ap.parse_args()

    model, signs, feature_set = BiLSTMClassifier.load(args.model)
    holistic = make_holistic()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Check camera permission or try --camera 1")

    buffer = deque(maxlen=config.MAX_FRAMES)
    label, conf, frame_no = "...", 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Landmarks come from the ORIGINAL frame, exactly like the recordings. Mirroring before this
        # would swap left and right hands and confuse the model. Only the display is mirrored.
        lm = frame_landmarks(holistic, frame)
        frame = cv2.flip(frame, 1)
        buffer.append(lm)
        frame_no += 1
        hands_visible = not (np.isnan(lm["left_hand"][0, 0]) and np.isnan(lm["right_hand"][0, 0]))

        if frame_no % 5 == 0 and len(buffer) >= 15:
            label, conf = predict_buffer(model, signs, feature_set, buffer)
            if conf < args.min_conf:
                label, conf = "...", 0.0

        for side in ("left_hand", "right_hand"):           # draw hand points
            h, w = frame.shape[:2]
            for p in lm[side]:
                if not np.isnan(p[0]):
                    cv2.circle(frame, (int((1 - p[0]) * w), int(p[1] * h)), 3, (0, 220, 0), -1)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 0), -1)
        text = f"{label}  ({conf:.0%})" if conf else label
        cv2.putText(frame, text, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        if not hands_visible:
            cv2.putText(frame, "hands not visible", (15, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("ISL demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    holistic.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
