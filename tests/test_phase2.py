import re

import numpy as np
import pytest

from trace_edu.config import load_config
from trace_edu.kb import INDEX, load_index
from trace_edu.retrieval import Index, chunk_document, recall_and_mrr, rrf

CFG = {"candidates": 10, "rrf_k": 60, "query_prefix": ""}
VOCAB = ["stack", "queue", "tree", "pointer", "egg"]
QUERIES = ["What is a stack?", "What is a queue?", "What is a tree?",
           "What is a pointer?", "What is a linked list?"]


def offsets(text):
    return [m.span() for m in re.finditer(r"\S+", text)]


def embed(texts):
    v = np.array([[t.lower().count(w) for w in VOCAB] + [0.1] for t in texts], dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def rerank(query, texts):
    q = set(re.findall(r"\w+", query.lower())) & set(VOCAB)
    return [5.0 if any(w in t.lower() for w in q) else -5.0 for t in texts]


def corpus():
    pages = [(1, "A stack is last in first out. " * 6), (2, "A queue is first in first out. " * 6),
             (3, "A tree has nodes. A pointer holds an address. " * 4)]
    return chunk_document("toy", pages, offsets, child_tokens=8, parent_tokens=32)


def index():
    parents, children = corpus()
    return Index(parents, children, embed([c.text for c in children]), embed, rerank, CFG)


def test_children_map_to_parents_and_respect_sizes():
    parents, children = corpus()
    by_id = {p.id: p for p in parents}
    assert all(c.text in by_id[c.parent_id].text for c in children)
    assert all(len(offsets(c.text)) <= 8 for c in children)
    assert all(len(offsets(p.text)) <= 32 for p in parents)


def test_rebuild_gives_same_results():
    a, b = index(), index()
    for q in QUERIES:
        assert a.search(q, 5) == b.search(q, 5)


def test_theta_filters_unrelated_query():
    assert index().search("how to boil an egg", 5, theta=0.3) == []
    assert index().search("What is a stack?", 5, theta=0.3)


def test_fusion_and_metrics():
    assert rrf([[1, 2], [2, 3]], 60)[0] == 2
    recall, mrr, n = recall_and_mrr({"a": ["x", "y"], "b": ["z"]}, {"a": {"y", "w"}, "b": set()}, 2)
    assert (recall, mrr, n) == (0.5, 0.5, 1)


@pytest.mark.live
def test_real_index():
    if not (INDEX / "manifest.json").exists():
        pytest.skip("index not built")
    idx, cfg = load_index(), load_config()
    for q in cfg["retrieval"]["unrelated_queries"]:
        assert idx.search(q, cfg["k"], cfg["theta"]) == []
    for q in QUERIES:
        assert idx.search(q, cfg["k"]) == idx.search(q, cfg["k"])
