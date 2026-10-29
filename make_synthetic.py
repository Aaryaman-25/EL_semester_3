"""
Makes FAKE landmark data so you can test every script before your real recordings exist.

The fake signers are built to behave like the paper's hypothesis:
  learners : slower, hold still at the start/end of each sign, pause between signs, small facial movement
  Deaf     : faster, no holds, smaller movements, slightly 'lazier' hand shapes, more facial movement,
             signs in a phrase blend straight into each other

Every file is tagged synthetic=True, and run_experiments.py prints a warning when it sees one.
These numbers prove the CODE works. They prove NOTHING about real signers. Delete the fake files
(python make_synthetic.py --clean) before running on real data.

  python make_synthetic.py            # 4 learners + 3 Deaf, 20 signs x 5 reps, 12 phrases x 3 reps
  python make_synthetic.py --clean
"""
import argparse
import shutil

import numpy as np
import pandas as pd

import config
from isl.data import save_npz
from isl.extract import N_FACE, N_HAND, N_POSE
from isl.features import FACE_POINTS, FACE_LEFT, FACE_RIGHT, FACE_NOSE

SIGNS = ["hello", "thank-you", "yes", "no", "please", "sorry", "good", "bad", "water", "food",
         "home", "school", "friend", "family", "help", "name", "what", "where", "today", "tomorrow"]
PHRASES = {"P01": "hello friend", "P02": "thank-you family", "P03": "what name",
           "P04": "where school", "P05": "help please", "P06": "good food",
           "P07": "sorry no", "P08": "water please", "P09": "today home good",
           "P10": "tomorrow school friend", "P11": "hello what name", "P12": "where home family"}


# ------------------------------------------------------------------ building blocks
def make_sign_library(rng):
    lib = {}
    common = np.column_stack([rng.uniform(-0.3, 0.6, 4), rng.uniform(-0.9, 0.3, 4)])
    for s in SIGNS:
        ctrl = common + rng.normal(0, 0.22, (4, 2))          # signs share a lot, so they are confusable
        lib[s] = {
            "ctrl": ctrl,
            "two_handed": rng.random() < 0.4,
            "curl_start": rng.uniform(0, 1, 5),
            "curl_end": rng.uniform(0, 1, 5),
            "angle": rng.uniform(-0.8, 0.8),
            "face": rng.normal(0, 0.03, (len(FACE_POINTS), 3)),
        }
    return lib


def make_signer(rng, group):
    return {
        "group": group,
        "centre": np.array([0.5 + rng.normal(0, 0.03), 0.6 + rng.normal(0, 0.03)]),
        "width": rng.uniform(0.22, 0.30),
        "offset": rng.normal(0, 0.08, 2),
        "amp": rng.uniform(0.95, 1.05),
        "curl_bias": rng.normal(0, 0.12, 5),
        "tempo": rng.uniform(0.9, 1.1),
        "face_layout": rng.normal(0, 0.12, (N_FACE, 3)),
    }


def hand_shape(curls, angle):
    """21 hand points relative to the wrist, in 'hand size' units."""
    pts = np.zeros((21, 3))
    base_angles = np.array([-1.0, -0.4, -0.1, 0.2, 0.5]) + angle
    for f in range(5):
        d = np.array([np.sin(base_angles[f]), -np.cos(base_angles[f])])
        for j in range(1, 5):
            reach = j * 0.28 * (1 - curls[f] * 0.55 * j / 4)
            pts[1 + 4 * f + (j - 1), :2] = d * (0.5 + reach) if j > 1 else d * 0.5
            pts[1 + 4 * f + (j - 1), 2] = -curls[f] * 0.1 * j
    pts[9, :2] = np.array([np.sin(base_angles[2]), -np.cos(base_angles[2])])   # middle knuckle ~1 unit away
    return pts


def path(ctrl, n):
    t = np.linspace(0, 1, len(ctrl))
    tt = np.linspace(0, 1, n)
    return np.column_stack([np.interp(tt, t, ctrl[:, 0]), np.interp(tt, t, ctrl[:, 1])])


def sign_segment(sign, signer, rng, holds=True):
    """Body-unit wrist path, curls and face intensity for one sign."""
    deaf = signer["group"] == "deaf"
    moves = int(rng.integers(26, 36) if deaf else rng.integers(40, 56))
    moves = max(10, int(moves * signer["tempo"]))
    hold = 0 if (deaf or not holds) else int(rng.integers(8, 13))
    ctrl = sign["ctrl"] * signer["amp"] + signer["offset"]
    if deaf:
        ctrl = ctrl.mean(0) + 0.65 * (ctrl - ctrl.mean(0))          # smaller, more compact movements
    p = path(ctrl, moves)
    p = np.vstack([np.repeat(p[:1], hold, 0), p, np.repeat(p[-1:], hold, 0)])
    n = len(p)
    a = np.linspace(0, 1, n)[:, None]
    curls = (1 - a) * sign["curl_start"] + a * sign["curl_end"] + signer["curl_bias"]
    if deaf:
        curls = 0.6 * curls + 0.4 * 0.3                         # hand shapes slightly 'undershot'
    face_amt = np.sin(np.linspace(0, np.pi, n)) * (1.0 if deaf else 0.3)
    return {"right": p, "curls": np.clip(curls, 0, 1), "face_amt": face_amt,
            "two": sign["two_handed"], "angle": sign["angle"], "face": sign["face"]}


def render(segments, signer, rng, idle=5):
    """Turn a list of motion segments into MediaPipe-style landmark arrays (image coordinates)."""
    right = np.vstack([s["right"] for s in segments])
    curls = np.vstack([s["curls"] for s in segments])
    face_amt = np.concatenate([s["face_amt"] for s in segments])
    two = np.concatenate([[s["two"]] * len(s["right"]) for s in segments])
    angle = np.concatenate([[s["angle"]] * len(s["right"]) for s in segments])
    face_vec = np.concatenate([np.repeat(s["face"][None], len(s["right"]), 0) for s in segments])

    n_act = len(right)
    T = n_act + 2 * idle
    c, w = signer["centre"], signer["width"]
    hand_px = 0.35 * w
    pose = np.full((T, N_POSE, 4), np.nan, np.float32)
    lh = np.full((T, N_HAND, 3), np.nan, np.float32)
    rh = np.full((T, N_HAND, 3), np.nan, np.float32)
    face = np.full((T, N_FACE, 3), np.nan, np.float32)

    for t in range(T):
        a = t - idle
        # body
        P = np.zeros((N_POSE, 4))
        P[:, 3] = 0.99
        P[0, :2] = c + [0, -0.75 * w]
        for i in range(1, 11):
            P[i, :2] = P[0, :2] + rng.normal(0, 0.01, 2)
        P[11, :2], P[12, :2] = c + [0.5 * w, 0], c + [-0.5 * w, 0]
        P[23, :2], P[24, :2] = c + [0.35 * w, 1.6 * w], c + [-0.35 * w, 1.6 * w]
        P[25:, :2] = c + [0, 2.5 * w]
        rest_r, rest_l = c + [-0.45 * w, 1.4 * w], c + [0.45 * w, 1.4 * w]
        rw, lw = rest_r, rest_l
        if 0 <= a < n_act:
            rw = c + right[a] * w + rng.normal(0, 0.01 * w, 2)
            if rng.random() > 0.03:                                  # occasional missed detection
                shp = hand_shape(curls[a], angle[a]) + rng.normal(0, 0.02, (21, 3))
                rh[t, :, :2] = rw + shp[:, :2] * hand_px
                rh[t, :, 2] = shp[:, 2] * hand_px
            if two[a]:
                lw = c + right[a] * [-1, 1] * w + rng.normal(0, 0.01 * w, 2)
                if rng.random() > 0.03:
                    shp = hand_shape(curls[a], -angle[a]) * [-1, 1, 1] + rng.normal(0, 0.02, (21, 3))
                    lh[t, :, :2] = lw + shp[:, :2] * hand_px
                    lh[t, :, 2] = shp[:, 2] * hand_px
        P[16, :2], P[15, :2] = rw, lw
        P[14, :2], P[13, :2] = (P[12, :2] + rw) / 2 + [-0.1 * w, 0], (P[11, :2] + lw) / 2 + [0.1 * w, 0]
        P[18, :2] = P[20, :2] = P[22, :2] = rw
        P[17, :2] = P[19, :2] = P[21, :2] = lw
        pose[t] = P
        # face
        fw = 0.55 * w
        nose = P[0, :2]
        F = np.zeros((N_FACE, 3))
        F[:, :2] = nose + signer["face_layout"][:, :2] * fw
        F[FACE_NOSE, :2] = nose
        F[FACE_LEFT, :2], F[FACE_RIGHT, :2] = nose + [-0.5 * fw, 0], nose + [0.5 * fw, 0]
        if 0 <= a < n_act:
            F[FACE_POINTS] += face_vec[a] * face_amt[a] * fw
        F[:, :2] += rng.normal(0, 0.002, (N_FACE, 2))
        face[t] = F
    return {"pose": pose, "left_hand": lh, "right_hand": rh, "face": face, "fps": 30.0}


def phrase(signs, lib, signer, rng):
    """Join several signs. Learners pause between signs; Deaf signers blend straight into the next one."""
    deaf = signer["group"] == "deaf"
    segs, spans, t = [], [], 0
    for i, s in enumerate(signs):
        seg = sign_segment(lib[s], signer, rng, holds=False)
        segs.append(seg)
        spans.append((s, t, t + len(seg["right"]) - 1))
        t += len(seg["right"])
        if i < len(signs) - 1:
            nxt = sign_segment(lib[signs[i + 1]], signer, rng, holds=False)
            n_tr = int(rng.integers(4, 7)) if deaf else int(rng.integers(6, 9))
            pause = 0 if deaf else int(rng.integers(10, 16))
            a = np.linspace(0, 1, n_tr)[:, None]
            tr = (1 - a) * seg["right"][-1] + a * nxt["right"][0]
            tr = np.vstack([tr, np.repeat(tr[-1:], pause, 0)])
            cur = np.repeat(((seg["curls"][-1] + nxt["curls"][0]) / 2)[None], len(tr), 0)
            segs.append({"right": tr, "curls": cur, "face_amt": np.zeros(len(tr)),
                         "two": seg["two"], "angle": seg["angle"], "face": seg["face"]})
            t += len(tr)
    return segs, spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learners", type=int, default=4)
    ap.add_argument("--deaf", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--phrase-reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true", help="delete synthetic files and stop")
    args = ap.parse_args()

    if args.clean:
        for folder in (config.LM_ISOLATED, config.LM_PHRASES):
            if folder.exists():
                shutil.rmtree(folder)
        for f in (config.PHRASES_CSV, config.ANNOTATIONS_CSV):
            if f.exists():
                f.unlink()
        print("Synthetic files removed.")
        return

    rng = np.random.default_rng(args.seed)
    lib = make_sign_library(rng)
    signers = {f"L{i + 1}": make_signer(rng, "learner") for i in range(args.learners)}
    signers.update({f"D{i + 1}": make_signer(rng, "deaf") for i in range(args.deaf)})

    n = 0
    for sid, sg in signers.items():
        for s in SIGNS:
            for r in range(1, args.reps + 1):
                arr = render([sign_segment(lib[s], sg, rng)], sg, rng)
                save_npz(config.LM_ISOLATED / f"{sid}_{s}_{r:02d}.npz", arr, synthetic=True)
                n += 1
    print(f"Wrote {n} fake isolated clips to {config.LM_ISOLATED}")

    ann, n = [], 0
    idle = 5
    for sid, sg in signers.items():
        for pid, text in PHRASES.items():
            for r in range(1, args.phrase_reps + 1):
                segs, spans = phrase(text.split(), lib, sg, rng)
                arr = render(segs, sg, rng, idle=idle)
                name = f"{sid}_{pid}_{r:02d}.npz"
                save_npz(config.LM_PHRASES / name, arr, synthetic=True)
                for s, a, b in spans:
                    ann.append({"file": name, "sign": s, "start_frame": a + idle, "end_frame": b + idle})
                n += 1
    pd.DataFrame([{"phrase_id": k, "signs": v} for k, v in PHRASES.items()]).to_csv(
        config.PHRASES_CSV, index=False)
    pd.DataFrame(ann).to_csv(config.ANNOTATIONS_CSV, index=False)
    print(f"Wrote {n} fake phrase clips to {config.LM_PHRASES}, plus phrases.csv and annotations.csv")
    print("REMEMBER: this is fake data for testing code only.")


if __name__ == "__main__":
    main()
