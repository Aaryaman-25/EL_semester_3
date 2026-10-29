"""
Trains one BiLSTM on the isolated clips and saves it to models/final.pt for the live demo.

  python train_final.py                  # learners only (default, matches the paper's setting)
  python train_final.py --include-deaf   # also use Deaf signers' clips (best model for a demo)
"""
import argparse

import numpy as np

import config
from isl.data import Dataset
from isl.models import BiLSTMClassifier


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--include-deaf", action="store_true")
    args = ap.parse_args()

    ds = Dataset(args.features)
    print(ds.summary())
    idx = np.arange(len(ds.X)) if args.include_deaf else np.flatnonzero(ds.group == "learner")
    model = BiLSTMClassifier(len(ds.signs), epochs=args.epochs).fit(ds.X[idx], ds.lengths[idx], ds.y[idx])
    config.MODELS.mkdir(exist_ok=True)
    path = config.MODELS / "final.pt"
    model.save(path, ds.signs, args.features)
    print(f"Saved {path} ({len(idx)} training clips, signs: {', '.join(ds.signs)})")


if __name__ == "__main__":
    main()
