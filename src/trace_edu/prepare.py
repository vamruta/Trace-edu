"""python -m trace_edu.prepare --accept-unlicensed [--mohler-dir DIR]"""
import argparse
import csv
import hashlib
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

from trace_edu.config import ROOT, load_config
from trace_edu.data import SPLITS, load_mohler, overlaps, scaled_sizes, split


def find_root(folder: Path) -> Path:
    hits = sorted(folder.rglob("docs/files"))
    if not hits:
        sys.exit(f"No docs/files under {folder}")
    return hits[0].parents[1]


def download(url: str, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "mohler.zip"
    if not archive.exists():
        try:
            urllib.request.urlretrieve(url, archive)
        except OSError as e:
            archive.unlink(missing_ok=True)
            sys.exit(f"Download failed: {e}\nReport this. No other source is used automatically.")
    print("archive sha256:", hashlib.sha256(archive.read_bytes()).hexdigest())
    with zipfile.ZipFile(archive) as z:
        z.extractall(dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-unlicensed", action="store_true",
                    help="use Mohler although no license is stated; do not redistribute")
    ap.add_argument("--mohler-dir", type=Path, help="use an already unpacked copy")
    args = ap.parse_args()
    if not args.accept_unlicensed:
        sys.exit("Mohler has no stated license. Re-run with --accept-unlicensed if you accept that.")
    cfg = load_config()
    data = cfg["data"]
    source = args.mohler_dir or download(data["mohler_url"], ROOT / "data" / "raw" / "mohler")
    items = load_mohler(find_root(source))
    sizes = scaled_sizes(data["mohler_splits"], len(items), data["mohler_reference_n"])
    manifest = split(items, sizes, cfg["seed"])
    assert overlaps(manifest) == 0

    processed, splits = ROOT / "data" / "processed", ROOT / "data" / "splits"
    processed.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    with open(processed / "mohler.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(it.model_dump_json() + "\n" for it in items)
    text = json.dumps(manifest, indent=1)
    (splits / "mohler.json").write_text(text, encoding="utf-8", newline="\n")

    where = {i: s for s, ids in manifest.items() for i in ids}
    counts = Counter((it.question_id, where[it.id]) for it in items)
    questions = sorted({it.question_id for it in items}, key=lambda q: tuple(map(int, q.split("."))))
    with open(ROOT / "reports" / "mohler_split_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question"] + SPLITS)
        w.writerows([q] + [counts[q, s] for s in SPLITS] for q in questions)

    empty = [it for it in items if it.student_answer.lower() in ("", "not answered")]
    print(f"answers {len(items)}, questions {len(questions)}, overlaps {overlaps(manifest)}")
    print("splits:", {s: len(v) for s, v in manifest.items()})
    print("marks:", dict(sorted(Counter(it.mark for it in items).items())))
    print(f"empty or 'not answered': {len(empty)}, their marks: {dict(Counter(it.mark for it in empty))}")
    print("manifest sha256:", hashlib.sha256(text.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
