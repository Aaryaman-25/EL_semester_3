"""
Simple movement measurements per clip, to DESCRIBE how learners and Deaf signers differ (Exp 5, part 2).
These numbers help explain the accuracy results in the paper ("Deaf signers were X% faster and paused less").
"""
import numpy as np

from isl.continuous import hand_speed
from isl.features import FACE_POINTS, FACE_NOSE, FACE_LEFT, FACE_RIGHT, active_range


def _pause_fraction(speed, rel_threshold):
    if len(speed) == 0:
        return np.nan
    moving = speed[speed > np.percentile(speed, 25)]
    ref = np.median(moving) if len(moving) else 1.0
    return float(np.mean(speed < rel_threshold * ref))


def measure(arrays, rel_threshold=0.35, fps=30.0):
    """A 'pause' frame = hand speed below rel_threshold x the clip's typical moving speed
    (the same rule the boundary detector uses)."""
    a, b = active_range(arrays)
    speed = hand_speed(arrays)[a:b]
    face = arrays["face"][a:b]
    fw = np.linalg.norm(face[:, FACE_LEFT, :2] - face[:, FACE_RIGHT, :2], axis=1)
    rel = (face[:, FACE_POINTS, :2] - face[:, FACE_NOSE:FACE_NOSE + 1, :2]) / fw[:, None, None]
    face_motion = np.nanmean(np.linalg.norm(np.diff(rel, axis=0), axis=2)) if len(rel) > 1 else np.nan
    return {
        "duration_s": (b - a) / fps,
        "mean_hand_speed": float(np.mean(speed)) if len(speed) else np.nan,
        "peak_hand_speed": float(np.max(speed)) if len(speed) else np.nan,
        "pause_fraction": _pause_fraction(speed, rel_threshold),
        "face_motion": float(face_motion),
    }
