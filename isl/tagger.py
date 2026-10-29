"""
Continuous signing model ("frame tagger").

The isolated-sign model looks at a whole clip and says ONE word. For continuous signing we need
something that says, for EVERY frame, "this frame is part of HELLO" or "this frame is a transition /
no sign" (called 'blank'). Reading those labels as a stream gives the sentence, with no pauses needed.

We have no recordings of real sentences to train on, so we MAKE practice sentences:
  1. Find the 'core' of each isolated clip (the frames where the hands are really signing).
  2. Join 2-4 clips end to end, cutting most of the resting time, so there are no pauses.
  3. Blend the end of one sign into the start of the next (like a real transition), label it 'blank'.
  4. Randomly speed each sign up or slow it down (0.75x-1.4x), so fast signing is covered.
  5. Sometimes insert a 'nothing' clip (random non-sign movement), labelled 'blank'.
A new random set of sentences is made every training round, so the model rarely sees the same one twice.

This "stitching" of isolated signs is a known way to train continuous recognition without sentence
data. Its weakness: real fluent transitions look different from blended ones. That is exactly what
testing on REAL phrases (record_phrases.py) checks.
"""
import numpy as np
import torch
import torch.nn as nn

BLANK = 0          # label 0 = transition / no sign; signs are 1..N
IGNORE = -100      # frames right at a sign's edge are not scored (the exact edge is fuzzy)

# positions of the hand 'place' and 'present' numbers inside a feature row (see isl/features.py):
# left hand = [63 shape, 3 place, 1 present], right hand = same, then face and pose.
L_PLACE, L_PRESENT = slice(63, 65), 66
R_PLACE, R_PRESENT = slice(130, 132), 133


# ------------------------------------------------------------------ finding the core of a clip
def hand_speed(feats):
    """Per-frame wrist speed (shoulder widths per frame), from the normalised features."""
    speed = np.zeros(len(feats))
    for place, present in ((L_PLACE, L_PRESENT), (R_PLACE, R_PRESENT)):
        p = feats[:, place]
        ok = (feats[:, present] > 0.5)
        v = np.zeros(len(feats))
        v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
        v[1:][~(ok[1:] & ok[:-1])] = 0.0
        speed = np.maximum(speed, v)
    return np.convolve(speed, np.ones(3) / 3, mode="same")


def core_range(feats, frac=0.3):
    """First and last frame where the hands move faster than frac x their top speed."""
    s = hand_speed(feats)
    if len(s) < 6 or s.max() <= 0:
        return 0, len(feats)
    idx = np.flatnonzero(s > frac * s.max())
    a, b = int(idx[0]), int(idx[-1]) + 1
    return (a, b) if b - a >= 4 else (0, len(feats))


# ------------------------------------------------------------------ making practice sentences
def change_speed(x, factor):
    """Play a (frames x features) clip 'factor' times as fast, by interpolating frames."""
    n = len(x)
    new_n = max(2, int(round(n / factor)))
    src = np.linspace(0, n - 1, new_n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (src - lo)[:, None]
    return (x[lo] * (1 - w) + x[hi] * w).astype(np.float32)


class Clip:
    def __init__(self, feats, label, signer, file):
        self.feats, self.label, self.signer, self.file = feats, label, signer, file
        self.core = core_range(feats)


def piece(clip, rng, fluent):
    """Cut one clip around its core and give per-frame labels."""
    a, b = clip.core
    pre = rng.integers(0, 4) if fluent else rng.integers(6, 16)
    post = rng.integers(0, 4) if fluent else rng.integers(6, 16)
    s, e = max(0, a - pre), min(len(clip.feats), b + post)
    x = clip.feats[s:e]
    y = np.full(len(x), BLANK)
    y[a - s:b - s] = clip.label
    factor = rng.uniform(0.75, 1.4)
    x2 = change_speed(x, factor)
    # map labels to the new length
    idx = np.clip(np.round(np.linspace(0, len(y) - 1, len(x2))).astype(int), 0, len(y) - 1)
    y2 = y[idx]
    if clip.label != BLANK:                      # don't score 2 frames on each side of the sign's edges
        inside = np.flatnonzero(y2 == clip.label)
        if len(inside) > 6:                      # (only if the sign is long enough to spare them)
            for edge in (inside[0], inside[-1] + 1):
                y2[max(0, edge - 2):min(len(y2), edge + 2)] = IGNORE
    return x2, y2


def make_sentence(sign_clips, nothing_clips, rng, n_min=2, n_max=4, p_pause=0.3, p_nothing=0.3):
    """One practice sentence: (frames x features) and per-frame labels."""
    k = int(rng.integers(n_min, n_max + 1))
    signers = sorted({c.signer for c in sign_clips})
    who = signers[rng.integers(len(signers))]
    pool = [c for c in sign_clips if c.signer == who]
    if len(pool) < 2:
        pool = sign_clips
    chosen = [pool[i] for i in rng.integers(0, len(pool), k)]
    if nothing_clips and rng.random() < p_nothing:
        chosen.insert(int(rng.integers(0, k + 1)), nothing_clips[rng.integers(len(nothing_clips))])
    xs, ys = [], []
    for i, clip in enumerate(chosen):
        x, y = piece(clip, rng, fluent=rng.random() > p_pause)
        if xs:                                   # blended transition from the previous sign
            n_tr = int(rng.integers(2, 8))
            w = np.linspace(0, 1, n_tr + 2)[1:-1, None]
            xs.append((xs[-1][-1] * (1 - w) + x[0] * w).astype(np.float32))
            ys.append(np.full(n_tr, BLANK))
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


# ------------------------------------------------------------------ the network
class _Net(nn.Module):
    def __init__(self, n_features, n_classes, hidden=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        h, _ = self.lstm(self.inp(x))
        return self.out(h)                       # a score for every class, for every frame


class FrameTagger:
    def __init__(self, signs, feature_set):
        self.signs = list(signs)                 # sign names; class i+1 = signs[i], class 0 = blank
        self.feature_set = feature_set
        self.net = None

    def _norm(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def fit(self, sign_clips, nothing_clips, epochs=30, per_epoch=400, batch=16, seed=0, log=print):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        allf = np.concatenate([c.feats for c in sign_clips + nothing_clips])
        self.mean, self.std = allf.mean(0), allf.std(0) + 1e-6
        self.net = _Net(allf.shape[1], len(self.signs) + 1)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3, weight_decay=1e-4)
        weights = torch.ones(len(self.signs) + 1)
        weights[BLANK] = 0.5                      # blank frames are common; don't let them dominate
        loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE)
        for ep in range(epochs):
            self.net.train()
            total = 0.0
            for _ in range(per_epoch // batch):
                seqs = [make_sentence(sign_clips, nothing_clips, rng) for _ in range(batch)]
                T = max(len(x) for x, _ in seqs)
                xb = np.zeros((batch, T, allf.shape[1]), np.float32)
                yb = np.full((batch, T), IGNORE)
                for i, (x, y) in enumerate(seqs):
                    xb[i, :len(x)] = self._norm(x) + rng.normal(0, 0.05, x.shape)
                    yb[i, :len(y)] = y
                logits = self.net(torch.from_numpy(xb))
                loss = loss_fn(logits.reshape(-1, logits.shape[-1]), torch.from_numpy(yb).reshape(-1).long())
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
            log(f"  round {ep + 1}/{epochs}: loss {total / max(1, per_epoch // batch):.3f}")
        return self

    @torch.no_grad()
    def frame_probs(self, feats):
        """(frames x features) -> (frames x classes) probabilities."""
        self.net.eval()
        x = torch.from_numpy(self._norm(feats))[None]
        return torch.softmax(self.net(x)[0], -1).numpy()

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "mean": self.mean, "std": self.std,
                    "signs": self.signs, "feature_set": self.feature_set,
                    "n_features": len(self.mean)}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        m = cls(ck["signs"], ck["feature_set"])
        m.net = _Net(ck["n_features"], len(ck["signs"]) + 1)
        m.net.load_state_dict(ck["state"])
        m.mean, m.std = ck["mean"], ck["std"]
        return m


# ------------------------------------------------------------------ turning frame labels into words
def decode(probs, signs, min_run=6, min_conf=0.6, smooth=5, max_gap=3):
    """
    Frame probabilities -> list of detected signs, each a dict:
      {sign, start, end, conf, accepted}
    accepted = False means "NOT IDENTIFIED" (the model saw a sign-like movement but wasn't confident).
    """
    lab = probs.argmax(1)
    if smooth > 1 and len(lab) >= smooth:             # majority vote in a small window removes flicker
        half = smooth // 2
        padded = np.pad(lab, half, mode="edge")
        lab = np.array([np.bincount(padded[i:i + smooth]).argmax() for i in range(len(lab))])
    runs, i = [], 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        runs.append([int(lab[i]), i, j])
        i = j
    merged = []                                       # join two runs of the same sign split by a tiny gap
    for r in runs:
        if r[0] == BLANK:
            merged.append(r)
            continue
        if len(merged) >= 2 and merged[-1][0] == BLANK and merged[-2][0] == r[0] \
                and merged[-1][2] - merged[-1][1] <= max_gap:
            merged.pop()
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    out = []
    for c, s, e in merged:
        if c == BLANK or e - s < min_run:
            continue
        conf = float(probs[s:e, c].mean())
        out.append({"sign": signs[c - 1], "start": s, "end": e, "conf": conf, "accepted": conf >= min_conf})
    return out


def word_error_rate(pred, true):
    d = np.zeros((len(pred) + 1, len(true) + 1), dtype=int)
    d[:, 0] = np.arange(len(pred) + 1)
    d[0, :] = np.arange(len(true) + 1)
    for i in range(1, len(pred) + 1):
        for j in range(1, len(true) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (pred[i - 1] != true[j - 1]))
    return d[-1, -1] / max(len(true), 1)
