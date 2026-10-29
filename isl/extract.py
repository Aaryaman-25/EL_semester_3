"""
Step 1 of the pipeline: video -> landmarks.

MediaPipe Holistic finds, in every frame:
  pose  : 33 body points (x, y, z, visibility)
  hands : 21 points per hand (x, y, z)
  face  : 468 face-mesh points (x, y, z)
x and y are fractions of the image width/height (0 to 1). z is rough depth.

If something is not detected in a frame (e.g. a hand leaves the picture), that frame is stored as NaN
("not a number"), so later steps know it was missing rather than at position 0.
"""
import cv2
import numpy as np

import config

N_POSE, N_HAND, N_FACE = 33, 21, 468


def _to_array(landmarks, n, with_visibility=False):
    width = 4 if with_visibility else 3
    if landmarks is None:
        return np.full((n, width), np.nan, dtype=np.float32)
    pts = landmarks.landmark
    if with_visibility:
        return np.array([[p.x, p.y, p.z, p.visibility] for p in pts], dtype=np.float32)
    return np.array([[p.x, p.y, p.z] for p in pts], dtype=np.float32)


def frame_landmarks(holistic, frame_bgr):
    """Run Holistic on one BGR frame and return a dict of arrays."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    res = holistic.process(rgb)
    return {
        "pose": _to_array(res.pose_landmarks, N_POSE, with_visibility=True),
        "left_hand": _to_array(res.left_hand_landmarks, N_HAND),
        "right_hand": _to_array(res.right_hand_landmarks, N_HAND),
        "face": _to_array(res.face_landmarks, N_FACE),
    }


def make_holistic():
    import mediapipe as mp
    return mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=1, refine_face_landmarks=False,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    )


def extract_video(path, holistic):
    """Return a dict of stacked arrays (frames x points x coords) plus video info."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1:
        fps = config.TARGET_FPS

    # Every video is converted to TARGET_FPS (30) BY TIME, so 1 second is always 30 frames:
    #   60 fps phone  -> keep every 2nd frame
    #   25 fps video (e.g. INCLUDE) -> roughly every 5th frame is used twice
    # Without this, a 25 fps signer would look 20% "slower" per frame than a 30 fps signer.
    frames = {"pose": [], "left_hand": [], "right_hand": [], "face": []}
    i, k = 0, 0                                    # i = source frame number, k = output frame number
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = None
        # output frame k shows time k/30 s, which is source frame round(k * fps / 30)
        while int(round(k * fps / config.TARGET_FPS)) == i:
            if lm is None:
                lm = frame_landmarks(holistic, frame)
            for name in frames:
                frames[name].append(lm[name])
            k += 1
        i += 1
    cap.release()

    if not frames["pose"]:
        raise IOError(f"No frames read from {path}")
    out = {name: np.stack(v) for name, v in frames.items()}
    out["fps"] = np.float32(config.TARGET_FPS)
    out["source_fps"] = np.float32(fps)
    return out


def detection_rates(arrays):
    """Fraction of frames where each part was found. Used as a recording-quality check."""
    def rate(a):
        return float(np.mean(~np.isnan(a[:, 0, 0])))
    lh, rh = arrays["left_hand"], arrays["right_hand"]
    any_hand = np.mean(~np.isnan(lh[:, 0, 0]) | ~np.isnan(rh[:, 0, 0]))
    return {
        "pose": rate(arrays["pose"]),
        "face": rate(arrays["face"]),
        "left_hand": rate(lh),
        "right_hand": rate(rh),
        "any_hand": float(any_hand),
    }
