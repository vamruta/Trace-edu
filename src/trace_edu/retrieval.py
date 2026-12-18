"""Parent/child chunks, BM25 + dense search, rank fusion, re-ranking, theta filter."""
import hashlib
import math
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi


class Chunk(BaseModel):
    id: str
    parent_id: str
    source: str
    page: int
    text: str


class Parent(BaseModel):
    id: str
    source: str
    page: int
    text: str


def read_pages(path: Path, skip=()) -> list[tuple[int, str]]:
    if path.suffix.lower() in (".txt", ".md"):
        return [(1, path.read_text(encoding="utf-8"))]
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"unsupported file type: {path.name}")
    from pypdf import PdfReader
    pages = []
    for n, page in enumerate(PdfReader(path).pages, 1):
        text = page.extract_text() or ""
        is_contents = len(re.findall(r"(?:\.\s?){5,}", text)) > 5  # dot leaders
        if n not in set(skip) and not is_contents:
            pages.append((n, text))
    return pages


def windows(spans, size):
    for i in range(0, len(spans), size):
        yield spans[i:i + size]


def chunk_document(source: str, pages, offsets, child_tokens: int, parent_tokens: int):
    """offsets(text) returns one (start, end) character span per token."""
    words, page_of = [], []
    for n, text in pages:
        text = " ".join(text.split())
        if text:
            page_of.append((sum(len(w) + 1 for w in words), n))
            words.append(text)
    full = " ".join(words)
    parents, children = [], []
    for span in windows(offsets(full), parent_tokens):
        start, end = span[0][0], span[-1][1]
        page = [n for pos, n in page_of if pos <= start][-1]
        body = full[start:end]
        pid = hashlib.sha256(f"{source}|{body}".encode()).hexdigest()[:12]
        parents.append(Parent(id=pid, source=source, page=page, text=body))
        for j, sub in enumerate(windows(span, child_tokens)):
            children.append(Chunk(id=f"{pid}.{j}", parent_id=pid, source=source, page=page,
                                  text=full[sub[0][0]:sub[-1][1]]))
    return parents, children


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_+#]+", text.lower())


def rrf(rankings: list[list[int]], k: int) -> list[int]:
    score = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            score[i] = score.get(i, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class Index:
    def __init__(self, parents, children, vectors, embed, rerank, cfg):
        """embed(list of str) -> unit vectors; rerank(query, list of str) -> raw scores."""
        import faiss
        self.parents = {p.id: p for p in parents}
        self.children = children
        self.embed, self.rerank, self.cfg = embed, rerank, cfg
        self.bm25 = BM25Okapi([tokenize(c.text) for c in children])
        self.dense = faiss.IndexFlatIP(vectors.shape[1])
        self.dense.add(np.asarray(vectors, dtype="float32"))

    def candidates(self, query: str, method: str) -> list[int]:
        n = min(self.cfg["candidates"], len(self.children))
        q = np.asarray(self.embed([self.cfg["query_prefix"] + query]), dtype="float32")
        dense = [int(i) for i in self.dense.search(q, n)[1][0]]
        if method == "dense":
            return dense
        scores = self.bm25.get_scores(tokenize(query))
        sparse = [int(i) for i in np.argsort(-scores, kind="stable")[:n] if scores[i] > 0]
        return rrf([sparse, dense], self.cfg["rrf_k"])[:n]

    def search(self, query: str, k: int, theta: float = 0.0, method: str = "hybrid") -> list[dict]:
        """Re-rank child chunks (parents would be cut off by the re-ranker's length limit),
        then return each parent once, with its best child's score."""
        ids = self.candidates(query, method)
        scores = self.rerank(query, [self.children[i].text for i in ids])
        best = {}
        for i, s in zip(ids, scores):
            pid = self.children[i].parent_id
            best[pid] = max(best.get(pid, 0.0), sigmoid(float(s)))
        ranked = sorted(best, key=lambda p: (-best[p], p))
        return [{"parent_id": p, "score": best[p], "source": self.parents[p].source,
                 "page": self.parents[p].page, "text": self.parents[p].text}
                for p in ranked if best[p] >= theta][:k]


def recall_and_mrr(ranked: dict[str, list[str]], relevant: dict[str, set], k: int):
    """Averaged over queries that have at least one relevant passage."""
    recalls, rr = [], []
    for q, gold in relevant.items():
        if not gold:
            continue
        got = ranked[q]
        recalls.append(len(gold & set(got[:k])) / len(gold))
        rr.append(next((1 / r for r, p in enumerate(got, 1) if p in gold), 0.0))
    return float(np.mean(recalls)), float(np.mean(rr)), len(recalls)
