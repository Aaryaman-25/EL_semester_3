"""
Project settings. Change things here, not inside the scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# Where your recordings go (see README for the file naming rule)
VIDEO_ISOLATED = DATA / "videos" / "isolated"
VIDEO_PHRASES = DATA / "videos" / "phrases"

# Where extracted landmarks are saved (one .npz file per video)
LM_ISOLATED = DATA / "landmarks" / "isolated"
LM_PHRASES = DATA / "landmarks" / "phrases"

# Text files describing the phrases and the hand-marked sign boundaries
PHRASES_CSV = DATA / "phrases.csv"          # phrase_id,signs   e.g.  P01,hello how you
ANNOTATIONS_CSV = DATA / "annotations.csv"  # file,sign,start_frame,end_frame

RESULTS = ROOT / "results"
MODELS = ROOT / "models"

# ---- INCLUDE dataset (Deaf students, St. Louis School for the Deaf, Chennai; CC BY 4.0) ----
INCLUDE_RECORD = "4010759"                         # Zenodo record number
INCLUDE_RAW = DATA / "include_raw"                 # downloaded zips and unpacked videos (not used directly)
INCLUDE_SIGNERS_CSV = DATA / "include_signers.csv" # your team writes which student (1-7) is in each video
# INCLUDE students become signers D11 ... D17 (or D10 if not labelled yet).
# Keep D1 ... D9 for Deaf signers you record yourselves, so the two never mix up.
INCLUDE_SIGNER_OFFSET = 10

# ---- Video / sequence settings ----
TARGET_FPS = 30          # every video is brought to 30 fps (60 fps videos keep every 2nd frame)
MAX_FRAMES = 150          # 30 fps x 3 s, as in your notes. Clips are padded or trimmed, never stretched.

# ---- Signer groups ----
# Signer IDs start with L (hearing learner) or D (Deaf signer): L1, L2, ..., D1, D2, ...
LEARNER_PREFIX = "L"
DEAF_PREFIX = "D"

# ---- Feature sets compared in Experiment 5 ----
FEATURE_SETS = ["hands", "hands_face", "hands_face_pose"]
DEFAULT_FEATURES = "hands_face_pose"

# ---- Training ----
SEEDS = [0, 1, 2]        # every experiment is repeated with these seeds; we report mean and spread
EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
HIDDEN = 64

# ---- Continuous signing ----
BOUNDARY_TOLERANCE = 5   # a detected boundary counts as correct if within 5 frames (~0.17 s) of the true one
WINDOW = 45              # sliding window length in frames (1.5 s)
STRIDE = 5               # sliding window step in frames
