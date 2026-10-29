"""
Reads information out of a file name.

Isolated sign clip:   L1_hello_03.mp4   -> signer L1, sign "hello", repetition 3
Phrase clip:          D2_P04_01.mp4     -> signer D2, phrase P04, repetition 1

Rules: use underscores ONLY as separators. For two-word signs use a hyphen: L1_thank-you_02.mp4
"""
from pathlib import Path
import re

import config

_PATTERN = re.compile(r"^(?P<signer>[A-Za-z]+\d+)_(?P<label>[A-Za-z0-9\-]+)_(?P<rep>\d+)$")


def parse(path):
    stem = Path(path).stem
    m = _PATTERN.match(stem)
    if not m:
        raise ValueError(
            f"Bad file name '{Path(path).name}'. Expected SIGNER_LABEL_REP, e.g. L1_hello_03.mp4"
        )
    signer = m["signer"].upper()
    if signer.startswith(config.DEAF_PREFIX):
        group = "deaf"
    elif signer.startswith(config.LEARNER_PREFIX):
        group = "learner"
    else:
        raise ValueError(f"Signer ID '{signer}' must start with L (learner) or D (Deaf).")
    return {"signer": signer, "label": m["label"].lower(), "rep": int(m["rep"]), "group": group}
