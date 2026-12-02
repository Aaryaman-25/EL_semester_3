"""
Makes the figures for slides / the report, from your real data. Saves to results/figures/.

  python make_figures.py                         # all three figures
  python make_figures.py --video data/videos/isolated/D13_hello_01.MOV   # choose the landmark example

  1. landmarks.png  - one video frame with MediaPipe Holistic landmarks drawn on it, next to the same
                      landmarks on black ("what the model actually sees")
  2. pipeline.png   - Video -> Landmarks -> Normalisation -> BiLSTM -> Sign prediction
  3. quality.png    - summary + sample rows of results/extraction_quality.csv
Each is also saved as .svg (sharp at any size in PowerPoint / Google Slides).

Tip: use an INCLUDE video for figure 1 (credit: INCLUDE dataset, Sridhar et al. 2020, CC BY 4.0)
rather than a video of a team member, unless they agree to their face being shown.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

import config

OUT = config.RESULTS / "figures"
INK, MUTED, ACCENT, FILL = "#1f2933", "#52606d", "#2f6fb0", "#e8f0f8"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {OUT / name}.png (+ .svg)")


# ------------------------------------------------------------------ 1. landmarks
def pick_video(arg):
    if arg:
        return Path(arg)
    vids = sorted(p for p in config.VIDEO_ISOLATED.glob("D1*_hello_*") if p.suffix.lower() in (".mp4", ".mov"))
    vids = vids or sorted(p for p in config.VIDEO_ISOLATED.iterdir() if p.suffix.lower() in (".mp4", ".mov"))
    if not vids:
        raise SystemExit("No videos in data/videos/isolated/. Use --video to choose one.")
    return vids[0]


def landmarks_figure(video):
    import mediapipe as mp
    hol, draw, styles = mp.solutions.holistic, mp.solutions.drawing_utils, mp.solutions.drawing_styles
    cap = cv2.VideoCapture(str(video))
    best, best_score = None, -1
    with hol.Holistic(static_image_mode=False, model_complexity=1) as h:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = h.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            score = (res.left_hand_landmarks is not None) + (res.right_hand_landmarks is not None) \
                + 0.5 * (res.face_landmarks is not None) + 0.5 * (res.pose_landmarks is not None)
            if score > best_score:                       # keep the frame where the most is detected
                best, best_score = (frame.copy(), res), score
    cap.release()
    if best is None:
        raise SystemExit(f"Could not read {video}")
    frame, res = best

    def draw_all(img):
        draw.draw_landmarks(img, res.face_landmarks, hol.FACEMESH_CONTOURS, None,
                            styles.get_default_face_mesh_contours_style())
        draw.draw_landmarks(img, res.pose_landmarks, hol.POSE_CONNECTIONS,
                            styles.get_default_pose_landmarks_style())
        for hand in (res.left_hand_landmarks, res.right_hand_landmarks):
            draw.draw_landmarks(img, hand, hol.HAND_CONNECTIONS, styles.get_default_hand_landmarks_style(),
                                styles.get_default_hand_connections_style())
        return img

    overlay = draw_all(frame.copy())
    skeleton = draw_all(np.zeros_like(frame))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, img, title in ((axes[0], overlay, "Video frame + MediaPipe Holistic landmarks"),
                           (axes[1], skeleton, "What the model sees (landmarks only)")):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, color=INK)
        ax.axis("off")
    fig.text(0.5, 0.01, "33 body + 2 x 21 hand + 468 face landmarks per frame", ha="center",
             fontsize=9, color=MUTED)
    save(fig, "landmarks")


# ------------------------------------------------------------------ 2. pipeline
def pipeline_figure():
    steps = [("Video", "webcam / INCLUDE\nconverted to 30 fps"),
             ("Landmark\nextraction", "MediaPipe Holistic\n543 points per frame"),
             ("Normalisation", "hand shape + position,\nface, body\n269 numbers per frame"),
             ("BiLSTM", "reads the sequence\nforwards and backwards"),
             ("Sign\nprediction", "one sign, or a\nsentence (continuous)")]
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.set_xlim(0, len(steps) * 2.4)
    ax.set_ylim(0.3, 2.8)
    ax.axis("off")
    for i, (name, note) in enumerate(steps):
        x = 0.2 + i * 2.4
        ax.add_patch(FancyBboxPatch((x, 1.45), 1.9, 1.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    linewidth=1.6, edgecolor=ACCENT, facecolor=FILL))
        ax.text(x + 0.95, 2.05, name, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        ax.text(x + 0.95, 0.85, note, ha="center", va="center", fontsize=8.5, color=MUTED)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 1.95, 2.05), (x + 2.55, 2.05), arrowstyle="-|>",
                                         mutation_scale=18, linewidth=1.8, color=INK,
                                         shrinkA=0, shrinkB=2, zorder=5))
    save(fig, "pipeline")


# ------------------------------------------------------------------ 3. quality report
def quality_figure():
    path = config.RESULTS / "extraction_quality.csv"
    if not path.exists():
        print("  skipped quality.png: results/extraction_quality.csv not found (run extract_landmarks.py)")
        return
    q = pd.read_csv(path)
    q["group"] = np.where(q.video.str.upper().str.startswith("D"), "Deaf (INCLUDE)", "Learner")
    rate = "any_hand_rate" if "any_hand_rate" in q else [c for c in q.columns if c.endswith("_rate")][0]
    summary = q.groupby("group").agg(clips=("video", "count"), hands_found=(rate, "mean"),
                                     flagged_low=("quality", lambda s: (s == "LOW").mean()))
    rows = [[g, int(r.clips), f"{r.hands_found:.0%}", f"{r.flagged_low:.0%}"] for g, r in summary.iterrows()]
    ordered = q.sort_values(rate)
    sample = pd.concat([ordered.head(4), ordered.tail(4)]) if len(q) > 8 else ordered
    cols = ["video", "frames_at_30fps", "source_fps", rate, "pose_rate", "quality"]
    cols = [c for c in cols if c in q.columns]

    fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), gridspec_kw={"height_ratios": [1, 2.2]})
    for ax in axes:
        ax.axis("off")
    t1 = axes[0].table(cellText=rows, colLabels=["Group", "Clips", "Hands found (mean)", "Flagged LOW"],
                       loc="center", cellLoc="center")
    axes[0].set_title("Extraction quality: summary", fontsize=11, color=INK, loc="left")
    cells = [[str(round(v, 2)) if isinstance(v, float) else str(v) for v in r] for r in sample[cols].values]
    widths = [0.30] + [0.70 / (len(cols) - 1)] * (len(cols) - 1)          # wider first column for file names
    t2 = axes[1].table(cellText=cells, colLabels=[c.replace("_", " ") for c in cols], loc="center",
                       cellLoc="center", colWidths=widths)
    axes[1].set_title("Sample rows (4 lowest and 4 highest hand-detection rates)", fontsize=11, color=INK, loc="left")
    for t in (t1, t2):
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        t.scale(1, 1.35)
        for (r, c), cell in t.get_celld().items():
            cell.set_edgecolor("#c9d2dc")
            if r == 0:
                cell.set_facecolor(FILL)
                cell.set_text_props(fontweight="bold", color=INK)
    save(fig, "quality")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="video for the landmark figure (default: an INCLUDE hello clip)")
    ap.add_argument("--only", choices=["landmarks", "pipeline", "quality"])
    args = ap.parse_args()
    if args.only in (None, "pipeline"):
        pipeline_figure()
    if args.only in (None, "quality"):
        quality_figure()
    if args.only in (None, "landmarks"):
        v = pick_video(args.video)
        print(f"  landmark example from {v.name}")
        landmarks_figure(v)
    print(f"Figures are in {OUT}")


if __name__ == "__main__":
    main()
