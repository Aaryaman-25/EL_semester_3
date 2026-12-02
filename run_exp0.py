"""
Experiment 0: control experiments for the fluency gap. Saves results/exp0_summary.csv and
results/exp0_reverse.csv (plus the per-clip predictions).

  python run_exp0.py                 # both models, 3 seeds (slow)
  python run_exp0.py --seeds 0       # one seed (faster)
  python run_exp0.py --models bilstm --features hands

(a) Leave-one-signer-out over EVERYONE (learners + Deaf): each person is tested by a model trained on
    all the other people, including the other group. If Deaf signers score well here, the INCLUDE
    videos are recognisable, and the low Deaf score in Experiment 1 comes from training ONLY on learners.
(b) Reverse direction: train on ALL Deaf signers, test on each learner. If this is also poor, the
    two groups differ both ways (signing style and/or recording conditions).

Note: unlabelled INCLUDE clips are all named D10, so D10 is several students treated as one. Their
clips can also appear in training when another student is tested, so the Deaf rows of (a) are an
upper estimate.
"""
import argparse

import numpy as np
import pandas as pd

import config
from isl.data import Dataset
from isl.models import MODELS
from run_experiments import SYNTHETIC_WARNING, prediction_rows, train_and_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bilstm", "forest"], choices=list(MODELS))
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = ap.parse_args()

    ds = Dataset(args.features)
    print(ds.summary())
    if ds.any_synthetic:
        print(SYNTHETIC_WARNING)
    learners, deaf = ds.signers("learner"), ds.signers("deaf")
    signers = learners + deaf
    if len(signers) < 2:
        raise SystemExit("Need at least 2 signers.")

    rows = []
    for model in args.models:
        for seed in args.seeds:
            # (a) leave one signer out, everyone else in training
            for held in signers:
                train = np.flatnonzero(~ds.mask([held]))
                test = np.flatnonzero(ds.mask([held]))
                pred, prob = train_and_test(ds, model, train, test, seed, args.epochs, False)
                rows += prediction_rows(ds, test, pred, prob, model=model, seed=seed,
                                        features=args.features, condition="leave_one_out")
            # (b) reverse: train on all Deaf signers, test on each learner
            if deaf and learners:
                train = np.flatnonzero(ds.mask(deaf))
                test = np.flatnonzero(ds.mask(learners))
                pred, prob = train_and_test(ds, model, train, test, seed, args.epochs, False)
                rows += prediction_rows(ds, test, pred, prob, model=model, seed=seed,
                                        features=args.features, condition="deaf_to_learner")
            print(f"  [exp0] {model} seed {seed} done")

    raw = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    raw.to_csv(config.RESULTS / "exp0_predictions.csv", index=False)

    # accuracy per test signer, averaged over seeds
    acc = raw.groupby(["condition", "model", "seed", "group", "test_signer"])["correct"].mean()
    per_signer = acc.groupby(["condition", "model", "group", "test_signer"]).mean().unstack("test_signer")
    # group summary: average over signers, then mean and spread over seeds
    by_group = acc.groupby(["condition", "model", "seed", "group"]).mean()
    summary = by_group.groupby(["condition", "model", "group"]).agg(["mean", "std"]).reset_index()
    summary.columns = ["condition", "model", "test_group", "accuracy", "accuracy_sd"]
    summary.to_csv(config.RESULTS / "exp0_summary.csv", index=False)
    per_signer.to_csv(config.RESULTS / "exp0_per_signer.csv")

    pd.set_option("display.width", 200)
    print(f"\nChance level = {1 / len(ds.signs):.1%} ({len(ds.signs)} signs)\n")
    print("Summary (accuracy on each group of test signers):")
    print(summary.round(3).to_string(index=False))
    print("\nPer signer (leave-one-signer-out):")
    print(per_signer.loc["leave_one_out"].round(2).to_string())
    print("\nHow to read this:")
    print("  leave_one_out / deaf high   -> Deaf videos ARE recognisable once Deaf signers are in training")
    print("  deaf_to_learner low         -> the groups differ in both directions")
    print(f"\nSaved results/exp0_summary.csv, results/exp0_per_signer.csv, results/exp0_predictions.csv")


if __name__ == "__main__":
    main()