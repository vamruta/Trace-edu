"""Usage: python scripts/mohler_stats.py <path to ShortAnswerGrading_v2.0/data>"""
import collections
import math
import sys
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

root = Path(sys.argv[1])


def read(q, name):
    return [float(x) for x in (root / "scores" / q / name).read_text().split()]


files = (root / "docs" / "files").read_text().split()
keep = [q for q in files if not q.startswith("#")]
ave, g1, g2 = [], [], []
for q in keep:
    scale = 2 if q.split(".")[0] in ("11", "12") else 1  # raw files use 0..10
    a = read(q, "ave")
    o = [x / scale for x in read(q, "other")]
    m = [x / scale for x in read(q, "me")]
    assert len(a) == len(o) == len(m), q
    ave += a
    g1 += o
    g2 += m


def up(x):
    return math.floor(x + 0.5)


n = len(ave)
dist = collections.Counter(map(up, ave))
print(f"questions listed {len(files)}, kept {len(keep)}, answers {n}")
print("marks after rounding half up:", dict(sorted(dist.items())))
print(f"always-5 baseline: exact {dist[5]/n:.3f}, within 1 {(dist[5]+dist[4])/n:.3f}")
print(f"grader vs grader: exact {sum(x == y for x, y in zip(g1, g2))/n:.3f}, "
      f"within 1 {sum(abs(x-y) <= 1 for x, y in zip(g1, g2))/n:.3f}, "
      f"QWK (half up) {cohen_kappa_score([up(x) for x in g1], [up(x) for x in g2], weights='quadratic'):.3f}")
