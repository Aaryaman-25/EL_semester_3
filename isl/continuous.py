"""
Tools for continuous signing (phrases of 2-4 signs).

1. Boundary detection (Exp 3)
   Hand speed is measured in every frame. Where the hands nearly stop, we guess one sign ended and the next
   began. This works when people PAUSE between signs (learners) and is expected to fail when they blend
   signs together (fluent Deaf signers). Measuring that failure is the point.

2. Boundary scoring
   A detected boundary is correct if it is within BOUNDARY_TOLERANCE frames of a true boundary.
   precision = correct detections / all detections, recall = true boundaries found / all true boundaries,
   F1 = balance of the two.

3. Recognition (Exp 2), two ways:
   a) segment-then-classify : cut at the detected boundaries, classify each piece with the isolated model
   b) sliding window (from your notes): classify overlapping windows, then merge runs of the same answer
      and take a majority vote

4. Word error rate (WER): how many signs were wrong, missing or extra, divided by the true number of signs.
"""
import numpy as np

import config
from isl.features import body_frame, frame_features


# ------------------------------------------------------------------ speed and boundaries
def hand_speed(arrays, smooth=5):
    """Speed of the faster-moving wrist in each frame, in shoulder-widths per frame."""
    centre, width = body_frame(arrays["pose"])
    speeds = []
    for side in ("left_hand", "right_hand"):
        w = arrays[side][:, 0, :2]
        pos = (w - centre[:, :2]) / width[:, None]
        v = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        v = np.concatenate([[0.0], v])
        v[np.isnan(v)] = 0.0
        speeds.append(v)
    s = np.maximum(*speeds)
    if smooth > 1:
        s = np.convolve(s, np.ones(smooth) / smooth, mode="same")
    return s


def _slow_runs(s, threshold, min_len, edge):
    """Stretches of frames where speed stays below threshold. Returns (start, end, mean speed)."""
    runs, start = [], None
    for i, slow in enumerate(np.append(s < threshold, False)):
        if slow and start is None:
            start = i
        elif not slow and start is not None:
            if i - start >= min_len and start >= edge and i <= len(s) - edge:
                runs.append((start, i, float(s[start:i].mean())))
            start = None
    return runs


def detect_boundaries(speed, n_signs=None, rel_threshold=0.35, min_gap=10, active=None):
    """
    Return frame numbers of guessed sign boundaries.

    A boundary = the middle of a 'slow stretch': at least 3 frames where hand speed stays below
    rel_threshold x the typical moving speed. Learners pause, so they produce clear slow stretches.
    Fluent signers often don't, which is exactly the failure this project measures.

    If n_signs is given ("oracle" mode), exactly n_signs-1 boundaries are returned (the clearest pauses,
    falling back to the slowest single frames). This tests WHERE boundaries are found, separately from
    HOW MANY are found.
    """
    a, b = active if active is not None else (0, len(speed))
    s = speed[a:b]
    if len(s) < 3:
        return []
    ref = np.median(s[s > np.percentile(s, 25)]) if np.any(s > 0) else 1.0
    edge = min_gap // 2

    def pick(candidates, limit=None):
        chosen = []
        for c in candidates:
            if all(abs(c - j) >= min_gap for j in chosen):
                chosen.append(c)
            if limit and len(chosen) == limit:
                break
        return chosen

    runs = _slow_runs(s, rel_threshold * ref, 3, edge)
    if n_signs is None:
        centres = [(r[0] + r[1]) // 2 for r in sorted(runs, key=lambda r: r[2])]
        return sorted(c + a for c in pick(centres))

    need = n_signs - 1
    # clearest pauses first: longest slow stretches, then slowest
    centres = [(r[0] + r[1]) // 2 for r in sorted(runs, key=lambda r: (-(r[1] - r[0]), r[2]))]
    chosen = pick(centres, need)
    if len(chosen) < need:                          # not enough pauses: use the slowest single frames
        minima = [i for i in range(edge, len(s) - edge)
                  if s[i] <= s[i - 1] and s[i] <= s[i + 1]]
        for i in sorted(minima, key=lambda i: s[i]):
            if all(abs(i - j) >= min_gap for j in chosen):
                chosen.append(i)
            if len(chosen) == need:
                break
    return sorted(c + a for c in chosen)


def true_boundaries(spans):
    """Spans = list of (sign, start, end). Boundary = midpoint of the gap between two signs."""
    spans = sorted(spans, key=lambda x: x[1])
    return [int(round((spans[i][2] + spans[i + 1][1]) / 2)) for i in range(len(spans) - 1)]


def boundary_scores(pred, true, tol=config.BOUNDARY_TOLERANCE):
    """Greedy one-to-one matching within tol frames. Returns (true positives, n_pred, n_true)."""
    unmatched = list(true)
    tp = 0
    for p in pred:
        if not unmatched:
            break
        j = int(np.argmin([abs(p - t) for t in unmatched]))
        if abs(p - unmatched[j]) <= tol:
            tp += 1
            unmatched.pop(j)
    return tp, len(pred), len(true)


def prf(tp, n_pred, n_true):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_true if n_true else 1.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


# ------------------------------------------------------------------ recognition
def _classify_chunks(model, feats, chunks):
    from isl.features import pad_or_trim
    X, L = [], []
    for a, b in chunks:
        x, l = pad_or_trim(feats[a:b])
        X.append(x)
        L.append(max(l, 1))
    return model.predict_proba(np.stack(X), np.array(L))


def segment_and_classify(model, signs, arrays, boundaries, active, feature_set):
    feats = frame_features(arrays, feature_set)
    a, b = active
    cuts = [a] + [c for c in boundaries if a < c < b] + [b]
    chunks = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] >= 4]
    if not chunks:
        return []
    prob = _classify_chunks(model, feats, chunks)
    return [signs[i] for i in prob.argmax(1)]


def sliding_window(model, signs, arrays, active, feature_set, window=config.WINDOW,
                   stride=config.STRIDE, min_conf=0.5, min_run=2):
    """Classify overlapping windows, keep confident ones, merge repeats (majority vote within each run)."""
    feats = frame_features(arrays, feature_set)
    a, b = active
    starts = list(range(a, max(a + 1, b - window + 1), stride))
    chunks = [(s, min(s + window, b)) for s in starts]
    prob = _classify_chunks(model, feats, chunks)
    labels = prob.argmax(1)
    conf = prob.max(1)
    seq = [int(l) if c >= min_conf else None for l, c in zip(labels, conf)]

    out, run = [], []
    for lab in seq + [None]:
        if lab is not None and (not run or lab == run[-1]):
            run.append(lab)
            continue
        if len(run) >= min_run:
            winner = max(set(run), key=run.count)
            if not out or out[-1] != signs[winner]:
                out.append(signs[winner])
        run = [lab] if lab is not None else []
    return out


def word_error_rate(pred, true):
    """Edit distance between two sign sequences, divided by the true length."""
    d = np.zeros((len(pred) + 1, len(true) + 1), dtype=int)
    d[:, 0] = np.arange(len(pred) + 1)
    d[0, :] = np.arange(len(true) + 1)
    for i in range(1, len(pred) + 1):
        for j in range(1, len(true) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (pred[i - 1] != true[j - 1]))
    return d[-1, -1] / max(len(true), 1)
