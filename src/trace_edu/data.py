"""Dataset loading and splitting."""
import csv
import html
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel, model_validator

SPLITS = ["router_train", "dev", "calibration", "test"]


class Item(BaseModel):
    id: str
    dataset: str
    question_id: str
    question: str
    reference_answer: str | None
    student_answer: str
    mark_raw: float
    mark: int
    max_mark: int

    @model_validator(mode="after")
    def on_scale(self):
        if not (0 <= self.mark <= self.max_mark and 0 <= self.mark_raw <= self.max_mark):
            raise ValueError(f"{self.id}: mark off the 0..{self.max_mark} scale")
        return self


def half_up(x: float) -> int:
    return math.floor(x + 0.5)


def clean(text: str) -> str:
    """Remove markup only; wording and spelling stay as the student wrote them."""
    text = re.sub(r"<br\s*/?>", " ", text)
    return " ".join(html.unescape(text).split())


def read_lines(path: Path) -> list[str]:
    """The source mixes UTF-8 and Latin-1."""
    out = []
    for line in path.read_bytes().splitlines():
        try:
            out.append(line.decode("utf-8"))
        except UnicodeDecodeError:
            out.append(line.decode("latin-1"))
    return out


def load_mohler(root: Path) -> list[Item]:
    """root is the folder holding docs/, raw/ and scores/."""
    def by_id(name):
        pairs = (l.split(maxsplit=1) for l in read_lines(root / "raw" / name) if l.strip())
        return {p[0]: clean(p[1]) if len(p) > 1 else "" for p in pairs}

    questions, references = by_id("questions"), by_id("answers")
    keep = [q for q in (root / "docs" / "files").read_text().split() if not q.startswith("#")]
    items = []
    for q in keep:
        answers = read_lines(root / "raw" / q)
        scores = (root / "scores" / q / "ave").read_text().split()
        if len(answers) != len(scores):
            raise ValueError(f"{q}: {len(answers)} answers but {len(scores)} scores")
        for i, (line, score) in enumerate(zip(answers, scores)):
            parts = line.split(maxsplit=1)
            if not parts or parts[0] != q:
                raise ValueError(f"{q} line {i + 1}: unexpected format")
            items.append(Item(
                id=f"mohler:{q}.{i}", dataset="mohler", question_id=q,
                question=questions[q], reference_answer=references[q],
                student_answer=clean(parts[1]) if len(parts) > 1 else "",
                mark_raw=float(score), mark=half_up(float(score)), max_mark=5))
    return items


def load_asap(tsv: Path, prompts: dict) -> list[Item]:
    """prompts: {set_number: {question, reference_answer, max_mark}}, filled in by the human.
    Score1 is the final human score. Sets not listed in prompts are skipped."""
    with open(tsv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    items = []
    for r in rows:
        p = prompts.get(int(r["EssaySet"]))
        if p is None:
            continue
        items.append(Item(
            id=f"asap:{r['Id']}", dataset="asap", question_id=r["EssaySet"],
            question=p["question"], reference_answer=p.get("reference_answer"),
            student_answer=clean(r["EssayText"]), mark_raw=float(r["Score1"]),
            mark=int(r["Score1"]), max_mark=p["max_mark"]))
    return items


def split(items: list[Item], sizes: dict, seed: int) -> dict[str, list[str]]:
    """Random within each question, spread proportionally, with exact split totals.
    Each answer gets a position in (0, 1) inside its question; splits are cut
    from the merged ordering. The last split (test) takes the rest."""
    if sum(sizes.values()) >= len(items):
        raise ValueError("split sizes leave no test data")
    groups = defaultdict(list)
    for it in items:
        groups[it.question_id].append(it.id)
    keyed = []
    for q in sorted(groups):
        rng = random.Random(f"{seed}:{q}")
        ids = sorted(groups[q])
        rng.shuffle(ids)
        keyed += [((pos + rng.random()) / len(ids), i) for pos, i in enumerate(ids)]
    ordered = [i for _, i in sorted(keyed)]
    out, start = {}, 0
    for name in SPLITS[:-1]:
        out[name] = sorted(ordered[start:start + sizes[name]])
        start += sizes[name]
    out["test"] = sorted(ordered[start:])
    return out


def scaled_sizes(sizes: dict, n: int, reference_n: int) -> dict:
    if abs(n - reference_n) <= 0.01 * reference_n:
        return dict(sizes)
    return {k: round(v * n / reference_n) for k, v in sizes.items()}


def overlaps(manifest: dict) -> int:
    ids = [i for v in manifest.values() for i in v]
    return len(ids) - len(set(ids))
