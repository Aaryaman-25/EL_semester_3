"""
Gets the parts of the INCLUDE dataset this project needs, and puts them in the project's format.

INCLUDE = isolated ISL word signs by Deaf students (St. Louis School for the Deaf, Chennai). CC BY 4.0.
The full dataset is 56.8 GB, split into zip files by category (Greetings, Colours, People, ...).
You only download the categories that contain your 20 signs.

Step by step:
  1. python prepare_include.py categories                  # see categories and their sizes
  2. python prepare_include.py download Greetings Colours  # download only these (can be resumed)
  3. python prepare_include.py signs                       # see which signs are inside, and how many videos
  4. python prepare_include.py import --signs hello thank-you yellow ...
         -> unpacks ONLY those signs' videos
         -> creates data/include_signers.csv for your team to fill in
         -> copies the videos into data/videos/isolated/ with project names, e.g. D13_hello_02.MOV
  5. Fill in the 'student' column (1-7) in data/include_signers.csv by watching the videos
     (it's the same 7 students throughout, so tell them apart by face/clothes).
  6. python prepare_include.py import                      # run again: files are renamed with the labels
  7. python extract_landmarks.py                           # as for your own videos

Unlabelled videos are named D10 ("unknown INCLUDE student"). Experiment 1 works with that;
Experiment 4 (adapt on one Deaf signer, test on another) needs the labels.
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import config

API = f"https://zenodo.org/api/records/{config.INCLUDE_RECORD}"
ZIPS = config.INCLUDE_RAW / "zips"
UNPACKED = config.INCLUDE_RAW / "videos"
VIDEO_EXT = {".mov", ".mp4", ".avi", ".m4v"}
INCLUDE_NAME = re.compile(rf"^D{config.INCLUDE_SIGNER_OFFSET // 10}\d_")   # D10_..D19_ = INCLUDE copies


# ------------------------------------------------------------------ small helpers
def norm(text):
    """'50. Yellow' -> 'yellow', 'Good Morning' -> 'good-morning' (same style as project file names)."""
    text = re.sub(r"^\s*\d+\s*[.)-]?\s*", "", text)
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def category_of(key):
    """'Days_and_Time_1of3.zip' -> 'Days_and_Time' (the part number is removed)."""
    stem = Path(key).stem
    return re.sub(r"[\s_-]*(\d+\s*of\s*\d+|part\s*\d+|\d+)$", "", stem, flags=re.I) or stem


def human(n_bytes):
    return f"{n_bytes / 1e9:.1f} GB" if n_bytes >= 1e9 else f"{n_bytes / 1e6:.0f} MB"


def fetch_file_list():
    try:
        with urllib.request.urlopen(API, timeout=60) as r:
            record = json.load(r)
    except Exception as e:
        sys.exit(f"Could not reach Zenodo ({e}). Check your internet connection and try again.")
    files = []
    for f in record.get("files", []):
        key = f["key"]
        if not key.lower().endswith(".zip"):
            continue
        url = f.get("links", {}).get("self") or f"{API}/files/{key}/content"
        files.append({"key": key, "size": int(f.get("size", 0)), "url": url,
                      "md5": str(f.get("checksum", "")).replace("md5:", ""),
                      "category": category_of(key)})
    if not files:
        sys.exit("Zenodo returned no zip files. The record may have changed; check "
                 f"https://zenodo.org/records/{config.INCLUDE_RECORD}")
    return files


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url, dest, size, expected_md5):
    """Download with resume: if the connection drops, run the same command again."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        print(f"  {dest.name}: already downloaded")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:          # server ignored the resume request: start again
            have = 0
        mode = "ab" if have else "wb"
        done, last = have, -1
        with open(part, mode) as out:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                pct = int(100 * done / size) if size else 0
                if pct != last and pct % 5 == 0:
                    print(f"\r  {dest.name}: {pct}% of {human(size)}", end="", flush=True)
                    last = pct
    print()
    if expected_md5 and md5(part) != expected_md5:
        part.unlink()
        sys.exit(f"  {dest.name}: download was corrupted (checksum mismatch). Run the command again.")
    part.rename(dest)


def videos_in_zips():
    """All video files inside the downloaded zips: list of (zip path, member name, sign, category)."""
    found = []
    for z in sorted(ZIPS.glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                p = Path(name)
                if p.suffix.lower() in VIDEO_EXT and not p.name.startswith("._") and len(p.parts) >= 2:
                    found.append((z, name, norm(p.parent.name), category_of(z.name)))
    return found


# ------------------------------------------------------------------ commands
def cmd_categories(_):
    files = fetch_file_list()
    by_cat = defaultdict(list)
    for f in files:
        by_cat[f["category"]].append(f)
    print(f"{'category':28s} {'parts':>5s} {'size':>9s}  downloaded")
    for cat, fs in sorted(by_cat.items()):
        got = sum((ZIPS / f["key"]).exists() for f in fs)
        print(f"{cat:28s} {len(fs):5d} {human(sum(f['size'] for f in fs)):>9s}  {got}/{len(fs)}")
    print("\nNext: python prepare_include.py download <category> [<category> ...]")


def cmd_download(args):
    files = fetch_file_list()
    wanted = {norm(c) for c in args.categories}
    chosen = [f for f in files if norm(f["category"]) in wanted]
    missing = wanted - {norm(f["category"]) for f in chosen}
    if missing:
        sys.exit(f"Unknown categories: {sorted(missing)}. Run 'python prepare_include.py categories'.")
    total = sum(f["size"] for f in chosen)
    free = shutil.disk_usage(config.DATA if config.DATA.exists() else config.ROOT).free
    print(f"Downloading {len(chosen)} zip files, {human(total)} in total (free disk space: {human(free)})")
    if total * 1.2 > free:
        sys.exit("Not enough free disk space. Choose fewer categories.")
    for f in chosen:
        download(f["url"], ZIPS / f["key"], f["size"], f["md5"])
    print("\nNext: python prepare_include.py signs")


def cmd_signs(_):
    vids = videos_in_zips()
    if not vids:
        sys.exit(f"No downloaded zips in {ZIPS}. Run the download step first.")
    counts = Counter((cat, sign) for _, _, sign, cat in vids)
    print(f"{'category':24s} {'sign (name to use)':28s} videos")
    for (cat, sign), n in sorted(counts.items()):
        print(f"{cat:24s} {sign:28s} {n}")
    print(f"\n{len(counts)} signs, {len(vids)} videos.")
    print("Next: python prepare_include.py import --signs <sign> <sign> ...")


def read_labels():
    if not config.INCLUDE_SIGNERS_CSV.exists():
        return {}
    with open(config.INCLUDE_SIGNERS_CSV, newline="") as f:
        return {r["video"]: r for r in csv.DictReader(f)}


def cmd_import(args):
    labels = read_labels()
    signs = {norm(s) for s in args.signs} if args.signs else {r["sign"] for r in labels.values()}
    if not signs:
        sys.exit("Say which signs to import: python prepare_include.py import --signs hello thank-you ...")

    # 1. unpack only the chosen signs' videos
    vids = [v for v in videos_in_zips() if v[2] in signs]
    found = {v[2] for v in vids}
    if signs - found:
        print(f"WARNING: not found in downloaded zips: {sorted(signs - found)} "
              "(download their category, or check spelling with the 'signs' command)")
    for zpath, member, sign, _ in vids:
        target = UNPACKED / sign / Path(member).name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf, zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

    # 2. update the labelling sheet, keeping any labels already filled in
    rows = []
    for _, member, sign, cat in sorted(vids, key=lambda v: (v[2], Path(v[1]).name)):
        rel = f"{sign}/{Path(member).name}"
        old = labels.get(rel, {})
        rows.append({"video": rel, "sign": sign, "category": cat, "student": old.get("student", "")})
    with open(config.INCLUDE_SIGNERS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "sign", "category", "student"])
        w.writeheader()
        w.writerows(rows)

    # 3. copy into data/videos/isolated with project names (old INCLUDE copies are replaced)
    config.VIDEO_ISOLATED.mkdir(parents=True, exist_ok=True)
    for old in config.VIDEO_ISOLATED.iterdir():
        if INCLUDE_NAME.match(old.name):
            old.unlink()
    # landmark files made from the old names would now be duplicates, so remove them too
    stale = [p for p in config.LM_ISOLATED.glob("*.npz") if INCLUDE_NAME.match(p.name)] \
        if config.LM_ISOLATED.exists() else []
    for p in stale:
        p.unlink()
    if stale:
        print(f"Removed {len(stale)} old INCLUDE landmark files; they will be re-extracted with the new names.")
    rep = Counter()
    unlabelled = 0
    for r in rows:
        s = str(r["student"]).strip()
        if s.isdigit() and 1 <= int(s) <= 9:
            signer = f"D{config.INCLUDE_SIGNER_OFFSET + int(s)}"
        else:
            signer = f"D{config.INCLUDE_SIGNER_OFFSET}"
            unlabelled += 1
        rep[(signer, r["sign"])] += 1
        src = UNPACKED / r["video"]
        dst = config.VIDEO_ISOLATED / f"{signer}_{r['sign']}_{rep[(signer, r['sign'])]:02d}{src.suffix}"
        shutil.copy2(src, dst)

    per_sign = Counter(r["sign"] for r in rows)
    print(f"Imported {len(rows)} INCLUDE videos for {len(per_sign)} signs into {config.VIDEO_ISOLATED}")
    for s, n in sorted(per_sign.items()):
        print(f"  {s:24s} {n} videos")
    print(f"\nLabelling sheet: {config.INCLUDE_SIGNERS_CSV}")
    if unlabelled:
        print(f"  {unlabelled} videos have no student number yet, so they are named D{config.INCLUDE_SIGNER_OFFSET}.\n"
              "  Fill in the 'student' column (1-7), then run 'python prepare_include.py import' again.")
    if args.probe:
        probe(config.VIDEO_ISOLATED)
    print("\nNext: python extract_landmarks.py --kind isolated --redo")


def probe(folder):
    """Show frame rate, size and length of the INCLUDE copies (useful for the paper's method section)."""
    import cv2
    stats = Counter()
    for v in sorted(folder.iterdir()):
        if not INCLUDE_NAME.match(v.name):
            continue
        cap = cv2.VideoCapture(str(v))
        fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        stats[(fps, size)] += 1
    print("\nINCLUDE video formats (fps, width x height): count")
    for (fps, size), n in stats.most_common():
        print(f"  {fps} fps, {size[0]}x{size[1]}: {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("categories", help="list categories and sizes").set_defaults(fn=cmd_categories)
    d = sub.add_parser("download", help="download whole categories")
    d.add_argument("categories", nargs="+")
    d.set_defaults(fn=cmd_download)
    sub.add_parser("signs", help="list signs inside downloaded zips").set_defaults(fn=cmd_signs)
    i = sub.add_parser("import", help="unpack chosen signs and copy them into the project")
    i.add_argument("--signs", nargs="+")
    i.add_argument("--probe", action="store_true", help="also report fps and resolution")
    i.set_defaults(fn=cmd_import)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
