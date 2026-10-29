"""
Step 2 of the pipeline: landmarks -> normalised numbers the model can learn from.

Why normalise? Without it, the model would learn "this person is tall" or "this person sat close to the
camera" instead of learning the sign. We remove those differences:

  * Hand SHAPE  : each hand's points relative to its own wrist, divided by hand size
                  (wrist -> middle-finger knuckle). Same hand shape = same numbers, wherever the hand is.
  * Hand PLACE  : the wrist position relative to the middle of the shoulders, divided by shoulder width.
                  Where a sign is made (chin, chest, forehead) matters in ISL, so we keep it separately.
  * Body (pose) : upper-body points relative to the shoulder midpoint, divided by shoulder width.
  * Face        : a small set of expressive points (eyebrows, eyes, lips) relative to the nose tip,
                  divided by face width.

Missing parts become 0, and a 0/1 flag says whether each hand was visible.

Then every clip is made exactly MAX_FRAMES long by PADDING (adding empty frames) or TRIMMING.
We never stretch or squeeze time, because signing speed is one of the things this project measures.
"""
import numpy as np

import config

# MediaPipe pose point numbers
L_SHOULDER, R_SHOULDER = 11, 12
UPPER_BODY = list(range(0, 17))          # nose ... wrists (legs and hips left out, often off-screen)

# Face-mesh point numbers for eyebrows, eyes, lips, nose tip and chin
FACE_POINTS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300,      # eyebrows
               33, 133, 159, 145, 362, 263, 386, 374,              # eyes
               61, 291, 0, 17, 13, 14, 78, 308,                    # lips
               1, 152]                                             # nose tip, chin
FACE_NOSE, FACE_LEFT, FACE_RIGHT = 1, 234, 454                     # for centring and scaling the face

WRIST, MIDDLE_KNUCKLE = 0, 9


def _fill_missing(series):
    """Replace missing (NaN) frames with the last seen value, so normalisers don't disappear."""
    out = series.copy()
    last = None
    for t in range(len(out)):
        if np.isnan(out[t]).any():
            if last is not None:
                out[t] = last
        else:
            last = out[t]
    # frames before the first detection: use the first detection
    first = next((out[t] for t in range(len(out)) if not np.isnan(out[t]).any()), None)
    if first is not None:
        for t in range(len(out)):
            if np.isnan(out[t]).any():
                out[t] = first
            else:
                break
    return out


def body_frame(pose):
    """Shoulder midpoint (T x 3) and shoulder width (T) for every frame."""
    ls = _fill_missing(pose[:, L_SHOULDER, :3])
    rs = _fill_missing(pose[:, R_SHOULDER, :3])
    centre = (ls + rs) / 2
    width = np.linalg.norm((ls - rs)[:, :2], axis=1)
    width = np.where(np.isnan(width) | (width < 1e-6), 1.0, width)
    centre = np.nan_to_num(centre, nan=0.5)
    return centre, width


def hand_features(hand, centre, width):
    """Returns (shape T x 63, place T x 3, present T x 1)."""
    present = ~np.isnan(hand[:, WRIST, 0])
    wrist = hand[:, WRIST:WRIST + 1, :]
    size = np.linalg.norm((hand[:, MIDDLE_KNUCKLE, :2] - hand[:, WRIST, :2]), axis=1)
    size = np.where(np.isnan(size) | (size < 1e-6), 1.0, size)
    shape = (hand - wrist) / size[:, None, None]
    place = (hand[:, WRIST, :] - centre) / width[:, None]
    shape = np.nan_to_num(shape.reshape(len(hand), -1), nan=0.0)
    place = np.nan_to_num(place, nan=0.0)
    return shape, place, present[:, None].astype(np.float32)


def face_features(face):
    nose = face[:, FACE_NOSE:FACE_NOSE + 1, :]
    fw = np.linalg.norm(face[:, FACE_LEFT, :2] - face[:, FACE_RIGHT, :2], axis=1)
    fw = np.where(np.isnan(fw) | (fw < 1e-6), 1.0, fw)
    f = (face[:, FACE_POINTS, :] - nose) / fw[:, None, None]
    return np.nan_to_num(f.reshape(len(face), -1), nan=0.0)


def pose_features(pose, centre, width):
    p = (pose[:, UPPER_BODY, :3] - centre[:, None, :]) / width[:, None, None]
    return np.nan_to_num(p.reshape(len(pose), -1), nan=0.0)


def frame_features(arrays, feature_set=config.DEFAULT_FEATURES):
    """Turn one clip's landmark arrays into a (T x F) feature matrix."""
    pose = arrays["pose"]
    centre, width = body_frame(pose)
    parts = []
    for side in ("left_hand", "right_hand"):
        shape, place, present = hand_features(arrays[side], centre, width)
        parts += [shape, place, present]
    if feature_set in ("hands_face", "hands_face_pose"):
        parts.append(face_features(arrays["face"]))
    if feature_set == "hands_face_pose":
        parts.append(pose_features(pose, centre, width))
    if feature_set not in config.FEATURE_SETS:
        raise ValueError(f"Unknown feature set {feature_set}; choose from {config.FEATURE_SETS}")
    return np.concatenate(parts, axis=1).astype(np.float32)


def active_range(arrays):
    """First and last frame where at least one hand is visible (cuts off idle time at the start/end)."""
    present = ~np.isnan(arrays["left_hand"][:, 0, 0]) | ~np.isnan(arrays["right_hand"][:, 0, 0])
    idx = np.flatnonzero(present)
    if len(idx) == 0:
        return 0, len(present)
    return int(idx[0]), int(idx[-1]) + 1


def pad_or_trim(x, max_frames=config.MAX_FRAMES):
    """Make a (T x F) clip exactly max_frames long. Returns (padded clip, real length)."""
    t = min(len(x), max_frames)
    out = np.zeros((max_frames, x.shape[1]), dtype=np.float32)
    out[:t] = x[:t]
    return out, t


def clip_to_sequence(arrays, feature_set=config.DEFAULT_FEATURES, trim_idle=True):
    """Full step 2 for one isolated-sign clip. Returns (padded features, real length, was_trimmed)."""
    feats = frame_features(arrays, feature_set)
    if trim_idle:
        a, b = active_range(arrays)
        feats = feats[a:b]
    seq, length = pad_or_trim(feats)
    return seq, length, len(feats) > config.MAX_FRAMES
