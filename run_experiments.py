"""
Runs the isolated-sign experiments and writes results to results/.

  Exp 1  Fluency gap
         a) "new person" drop: train on all learners but one, test on the one left out (repeat for each)
         b) "learner -> Deaf" drop: train on all learners, test on each Deaf signer
         fluency gap = accuracy on new learners - accuracy on Deaf signers
  Exp 4  Few-shot fix: add k clips per sign from one Deaf signer to training, test on another Deaf signer
  Exp 5  Feature sets: Exp 1 repeated with hands / hands+face / hands+face+pose

Examples
  python run_experiments.py --exp 1
  python run_experiments.py --exp all --models bilstm forest
  python run_experiments.py --exp 1 --quick          (fewer epochs, for checking that things run)
  python run_experiments.py --exp 1 --speed-aug      (test speed augmentation as a cheap fix)
"""
import argparse
from itertools import permutations

import numpy as np
import pandas as pd

import config
from isl.data import Dataset
from isl.models import MODELS

SYNTHETIC_WARNING = """
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
  This data is SYNTHETIC (made by make_synthetic.py). The numbers below only show
  that the code works. NEVER put them in a report, slide or paper.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
"""


def train_and_test(ds, model_name, train_idx, test_idx, seed, epochs, speed_aug, train_weights=None):
    Model = MODELS[model_name]
    m = Model(len(ds.signs), seed=seed, epochs=epochs, speed_aug=speed_aug)
    tr = np.asarray(train_idx)
    if train_weights is not None:            # repeat some training clips (used by the few-shot experiment)
        tr = np.repeat(tr, train_weights)
    m.fit(ds.X[tr], ds.lengths[tr], ds.y[tr])
    prob = m.predict_proba(ds.X[test_idx], ds.lengths[test_idx])
    pred = prob.argmax(1)
    return pred, prob


def prediction_rows(ds, test_idx, pred, prob, **info):
    rows = []
    for j, i in enumerate(test_idx):
        rows.append({**info, "file": ds.files[i], "test_signer": ds.signer[i], "group": ds.group[i],
                     "true": ds.signs[ds.y[i]], "pred": ds.signs[pred[j]],
                     "correct": int(pred[j] == ds.y[i]), "confidence": float(prob[j].max())})
    return rows


def exp1(ds, model_names, seeds, epochs, speed_aug, feature_set):
    learners, deaf = ds.signers("learner"), ds.signers("deaf")
    if len(learners) < 2:
        raise SystemExit("Exp 1 needs at least 2 learner signers.")
    rows = []
    for model in model_names:
        for seed in seeds:
            # a) new-person drop: leave one learner out
            for held in learners:
                train = np.flatnonzero(ds.mask(set(learners) - {held}))
                test = np.flatnonzero(ds.mask([held]))
                pred, prob = train_and_test(ds, model, train, test, seed, epochs, speed_aug)
                rows += prediction_rows(ds, test, pred, prob, model=model, seed=seed,
                                        features=feature_set, condition="new_learner")
            # b) learner -> Deaf
            if deaf:
                train = np.flatnonzero(ds.mask(learners))
                test = np.flatnonzero(ds.mask(deaf))
                pred, prob = train_and_test(ds, model, train, test, seed, epochs, speed_aug)
                rows += prediction_rows(ds, test, pred, prob, model=model, seed=seed,
                                        features=feature_set, condition="deaf")
            print(f"  [exp1] {model} seed {seed} done")
    return pd.DataFrame(rows)


def summarise_exp1(raw):
    # accuracy per test signer, then average over signers, then mean/std over seeds
    per_signer = raw.groupby(["features", "model", "seed", "condition", "test_signer"])["correct"].mean()
    per_seed = per_signer.groupby(["features", "model", "seed", "condition"]).mean().unstack("condition")
    out = []
    for (feat, model), g in per_seed.groupby(level=["features", "model"]):
        row = {"features": feat, "model": model,
               "new_learner_acc": g["new_learner"].mean(), "new_learner_sd": g["new_learner"].std(ddof=0)}
        if "deaf" in g:
            gap = g["new_learner"] - g["deaf"]
            row.update({"deaf_acc": g["deaf"].mean(), "deaf_sd": g["deaf"].std(ddof=0),
                        "fluency_gap": gap.mean(), "fluency_gap_sd": gap.std(ddof=0)})
        out.append(row)
    return pd.DataFrame(out)


def exp4(ds, model_names, seeds, epochs, speed_aug, ks, max_pairs=None):
    learners, deaf = ds.signers("learner"), ds.signers("deaf")
    if not deaf:
        print("  [exp4] skipped: no Deaf signers in the data yet.")
        return pd.DataFrame()
    pairs = list(permutations(deaf, 2)) if len(deaf) >= 2 else [(deaf[0], deaf[0])]
    pairs = pairs[:max_pairs] if max_pairs else pairs
    if len(deaf) == 1:
        print("  [exp4] only one Deaf signer: adapting and testing on the SAME person (weaker result).")
    learner_idx = np.flatnonzero(ds.mask(learners))
    rows = []
    for model in model_names:
        for seed in seeds:
            for adapt_signer, test_signer in pairs:
                for k in ks:
                    a_mask = (ds.signer == adapt_signer)
                    # k clips per sign from the adaptation signer (lowest repetition numbers first)
                    adapt_idx = []
                    for c in range(len(ds.signs)):
                        cand = np.flatnonzero(a_mask & (ds.y == c))
                        cand = cand[np.argsort(ds.rep[cand])]
                        adapt_idx += list(cand[:k])
                    adapt_idx = np.array(adapt_idx, dtype=int)
                    test_idx = np.flatnonzero(ds.signer == test_signer)
                    test_idx = np.setdiff1d(test_idx, adapt_idx)     # never test on a clip we trained on
                    if len(test_idx) == 0:
                        continue
                    train = np.concatenate([learner_idx, adapt_idx])
                    # repeat the few Deaf clips so they make up about a quarter of what the model sees
                    w = np.ones(len(train), dtype=int)
                    if len(adapt_idx):
                        w[len(learner_idx):] = max(1, round(len(learner_idx) / (3 * len(adapt_idx))))
                    pred, prob = train_and_test(ds, model, train, test_idx, seed, epochs, speed_aug, w)
                    rows += prediction_rows(ds, test_idx, pred, prob, model=model, seed=seed, k=k,
                                            adapt_signer=adapt_signer)
            print(f"  [exp4] {model} seed {seed} done")
    return pd.DataFrame(rows)


def summarise_exp4(raw):
    if raw.empty:
        return raw
    acc = raw.groupby(["model", "seed", "k", "adapt_signer", "test_signer"])["correct"].mean()
    acc = acc.groupby(["model", "seed", "k"]).mean()
    return acc.groupby(["model", "k"]).agg(["mean", "std"]).rename(
        columns={"mean": "deaf_acc", "std": "deaf_acc_sd"}).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="1", choices=["1", "4", "5", "all"])
    ap.add_argument("--models", nargs="+", default=["bilstm", "forest"], choices=list(MODELS))
    ap.add_argument("--features", default=config.DEFAULT_FEATURES, choices=config.FEATURE_SETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS)
    ap.add_argument("--ks", nargs="+", type=int, default=[0, 1, 3, 5])
    ap.add_argument("--speed-aug", action="store_true", help="train with random speed changes")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--quick", action="store_true", help="few epochs, one seed: just check it runs")
    args = ap.parse_args()

    epochs = 4 if args.quick else args.epochs
    seeds = args.seeds[:1] if args.quick else args.seeds
    ks = [0, 3] if args.quick else args.ks
    config.RESULTS.mkdir(exist_ok=True)
    tag = "_speedaug" if args.speed_aug else ""

    ds = Dataset(args.features)
    print(ds.summary())
    if ds.any_synthetic:
        print(SYNTHETIC_WARNING)

    if args.exp in ("1", "all"):
        print("\nExperiment 1: fluency gap")
        raw = exp1(ds, args.models, seeds, epochs, args.speed_aug, args.features)
        raw.to_csv(config.RESULTS / f"exp1_predictions{tag}.csv", index=False)
        s = summarise_exp1(raw)
        s.to_csv(config.RESULTS / f"exp1_summary{tag}.csv", index=False)
        print(s.round(3).to_string(index=False))

    if args.exp in ("4", "all"):
        print("\nExperiment 4: few-shot fix")
        raw = exp4(ds, args.models, seeds, epochs, args.speed_aug, ks, max_pairs=1 if args.quick else None)
        if not raw.empty:
            raw.to_csv(config.RESULTS / f"exp4_predictions{tag}.csv", index=False)
            s = summarise_exp4(raw)
            s.to_csv(config.RESULTS / f"exp4_summary{tag}.csv", index=False)
            print(s.round(3).to_string(index=False))

    if args.exp in ("5", "all"):
        print("\nExperiment 5: feature sets")
        tables = []
        for fs in config.FEATURE_SETS:
            d = Dataset(fs)
            tables.append(summarise_exp1(exp1(d, args.models, seeds, epochs, args.speed_aug, fs)))
        s = pd.concat(tables, ignore_index=True)
        s.to_csv(config.RESULTS / f"exp5_summary{tag}.csv", index=False)
        print(s.round(3).to_string(index=False))

    if ds.any_synthetic:
        print(SYNTHETIC_WARNING)
    print(f"\nResults saved in {config.RESULTS}")


if __name__ == "__main__":
    main()
