"""
Shows what MediaPipe Holistic "sees": body, hand and face points drawn live on the webcam
(or on a video file). Step 1 of the pipeline, made visible. Good for presentations.

  python show_landmarks.py                         # webcam
  python show_landmarks.py --video some_clip.MOV   # a recorded video, e.g. an INCLUDE clip
  python show_landmarks.py --save demo.mp4         # also save the drawn video (for slides / backup)

Keys: q = quit, s = save a screenshot into results/
On macOS, allow camera access for Terminal the first time, then run it again.
"""
import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="use a video file instead of the webcam")
    ap.add_argument("--save", help="write the drawn video to this file (.mp4)")
    ap.add_argument("--no-window", action="store_true", help="don't open a window (for testing)")
    args = ap.parse_args()

    draw = mp.solutions.drawing_utils
    styles = mp.solutions.drawing_styles
    hol = mp.solutions.holistic
    holistic = hol.Holistic(static_image_mode=False, model_complexity=1,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera/video. Check camera permission or try --camera 1")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    writer, shots, frames, t0 = None, 0, 0, time.time()
    RESULTS.mkdir(exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))   # landmarks from the original frame

        draw.draw_landmarks(frame, res.face_landmarks, hol.FACEMESH_CONTOURS, None,
                            styles.get_default_face_mesh_contours_style())
        draw.draw_landmarks(frame, res.pose_landmarks, hol.POSE_CONNECTIONS,
                            styles.get_default_pose_landmarks_style())
        for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
            draw.draw_landmarks(frame, hand, hol.HAND_CONNECTIONS,
                                styles.get_default_hand_landmarks_style(),
                                styles.get_default_hand_connections_style())

        if not args.video:
            frame = cv2.flip(frame, 1)                                    # mirror only the display
        found = [name for name, lm in (("body", res.pose_landmarks), ("face", res.face_landmarks),
                                       ("left hand", res.left_hand_landmarks),
                                       ("right hand", res.right_hand_landmarks)) if lm]
        frames += 1
        speed = frames / max(time.time() - t0, 1e-6)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, f"found: {', '.join(found) or 'nothing'}   ({speed:.0f} frames/s)",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
            writer.write(frame)
        if args.no_window:
            continue
        cv2.imshow("MediaPipe Holistic (q = quit, s = screenshot)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shots += 1
            path = RESULTS / f"landmarks_screenshot_{shots}.png"
            cv2.imwrite(str(path), frame)
            print(f"saved {path}")

    cap.release()
    holistic.close()
    if writer:
        writer.release()
        print(f"saved video to {args.save}")
    cv2.destroyAllWindows()
    print(f"{frames} frames processed")


if __name__ == "__main__":
    main()