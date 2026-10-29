"""
Loads the saved landmark files into arrays the models can use.
"""
from pathlib import Path

import numpy as np

import config
from isl import naming
from isl.features import clip_to_sequence

KEYS = ("pose", "left_hand", "right_hand", "face")


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in KEYS}
        d["fps"] = float(z["fps"])
        d["synthetic"] = bool(z["synthetic"]) if "synthetic" in z.files else False
    return d


def save_npz(path, arrays, synthetic=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: arrays[k] for k in KEYS}, fps=np.float32(arrays["fps"]),
                        synthetic=np.bool_(synthetic))


class Dataset:
    """All isolated clips: X (N x frames x features), lengths, labels, signer, group, rep."""

    def __init__(self, feature_set=config.DEFAULT_FEATURES, folder=config.LM_ISOLATED):
        files = sorted(Path(folder).glob("*.npz"))
        if not files:
            raise FileNotFoundError(
                f"No landmark files in {folder}. Run extract_landmarks.py (or make_synthetic.py to practise)."
            )
        X, lengths, meta, trimmed = [], [], [], 0
        self.any_synthetic = False
        for f in files:
            arrays = load_npz(f)
            self.any_synthetic |= arrays["synthetic"]
            seq, length, was_trimmed = clip_to_sequence(arrays, feature_set)
            trimmed += was_trimmed
            X.append(seq)
            lengths.append(length)
            meta.append(naming.parse(f))
        self.X = np.stack(X)
        self.lengths = np.array(lengths)
        self.signs = sorted({m["label"] for m in meta})
        self.label_to_id = {s: i for i, s in enumerate(self.signs)}
        self.y = np.array([self.label_to_id[m["label"]] for m in meta])
        self.signer = np.array([m["signer"] for m in meta])
        self.group = np.array([m["group"] for m in meta])
        self.rep = np.array([m["rep"] for m in meta])
        self.files = [f.name for f in files]
        self.n_trimmed = trimmed

    def signers(self, group):
        return sorted(set(self.signer[self.group == group]))

    def mask(self, signers):
        return np.isin(self.signer, list(signers))

    def summary(self):
        lines = [f"{len(self.X)} clips, {len(self.signs)} signs, feature size {self.X.shape[2]}"]
        for g in ("learner", "deaf"):
            s = self.signers(g)
            lines.append(f"  {g:8s}: {len(s)} signers {s}  ({int(np.sum(self.group == g))} clips)")
        if self.n_trimmed:
            lines.append(f"  NOTE: {self.n_trimmed} clips were longer than {config.MAX_FRAMES} frames and were cut.")
        return "\n".join(lines)
