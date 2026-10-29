"""
Trains the single-sign demo model WITHOUT some people's clips, so they can test it as NEW users.

  python train_demo_excluding.py --exclude L2
  python live_sentence.py --model models/final_without_L2.pt

Same as train_demo.py (INCLUDE + webcam clips + 'nothing' clips, speed augmentation on), except
every clip from the excluded signers is left out. Saves to a SEPARATE file, so your normal demo
model (models/final.pt) is not touched.
"""
import argparse

import numpy as np

import config
from isl.data import Dataset
from isl.models import BiLSTMClassifier

LM_DEMO = config.DATA / "landmarks" / "demo"


def keep(ds, exclude):
    m = ~np.isin(ds.signer, list(exclude))
    return ds.X[m], ds.lengths[m], [ds.signs[i] for i in ds.y[m]], sorted(set(ds.signer[m]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", nargs="+", required=True, help="signer IDs to leave out, e.g. L2")
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = ap.parse_args()
    exclude = {s.upper() for s in args.exclude}

    X, L, labels, who = keep(Dataset(args.features), exclude)
    if LM_DEMO.exists() and any(LM_DEMO.glob("*.npz")):
        X2, L2, labels2, who2 = keep(Dataset(args.features, folder=LM_DEMO), exclude)
        X, L, labels, who = np.concatenate([X, X2]), np.concatenate([L, L2]), labels + labels2, sorted(set(who) | set(who2))
    if len(X) == 0:
        raise SystemExit("No clips left after excluding those signers.")
    signs = sorted(set(labels))
    y = np.array([signs.index(s) for s in labels])
    print(f"Left out: {sorted(exclude)}.  Training on {len(X)} clips from {who}")
    print("Clips per class:", {s: labels.count(s) for s in signs})

    model = BiLSTMClassifier(len(signs), epochs=args.epochs, speed_aug=True).fit(X, L, y)
    config.MODELS.mkdir(exist_ok=True)
    path = config.MODELS / f"final_without_{'_'.join(sorted(exclude))}.pt"
    model.save(path, signs, args.features)
    print(f"Saved {path}")
    print(f"Test yourself as a new user:  python live_sentence.py --model {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
