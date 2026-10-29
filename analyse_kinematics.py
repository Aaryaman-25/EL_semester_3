"""
Describes HOW learners and Deaf signers move differently (duration, speed, pauses, facial movement).
Use this table in the paper to explain the accuracy results.

  python analyse_kinematics.py
Writes results/kinematics_per_clip.csv and results/kinematics_by_group.csv
"""
from pathlib import Path

import pandas as pd

import config
from isl import naming
from isl.data import load_npz
from isl.kinematics import measure
from run_experiments import SYNTHETIC_WARNING


def main():
    rows, synthetic = [], False
    for kind, folder in (("isolated", config.LM_ISOLATED), ("phrase", config.LM_PHRASES)):
        for f in sorted(Path(folder).glob("*.npz")):
            arrays = load_npz(f)
            synthetic |= arrays["synthetic"]
            m = naming.parse(f)
            rows.append({"file": f.name, "kind": kind, "signer": m["signer"], "group": m["group"],
                         **measure(arrays, fps=arrays["fps"])})
    if not rows:
        raise SystemExit("No landmark files found.")
    df = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    df.to_csv(config.RESULTS / "kinematics_per_clip.csv", index=False)
    cols = ["duration_s", "mean_hand_speed", "peak_hand_speed", "pause_fraction", "face_motion"]
    # average per signer first, so a signer with more clips doesn't count more
    per_signer = df.groupby(["kind", "group", "signer"])[cols].mean()
    by_group = per_signer.groupby(["kind", "group"]).agg(["mean", "std"])
    by_group.to_csv(config.RESULTS / "kinematics_by_group.csv")
    if synthetic:
        print(SYNTHETIC_WARNING)
    pd.set_option("display.width", 160)
    print(per_signer.groupby(["kind", "group"]).mean().round(3).to_string())
    print("\nSaved results/kinematics_per_clip.csv and results/kinematics_by_group.csv")


if __name__ == "__main__":
    main()
