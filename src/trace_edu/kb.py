"""python -m trace_edu.kb download | build | search "..." | coverage | label | evaluate"""
import argparse
import csv
import hashlib
import json
import random
import sys
import urllib.request

import numpy as np
import yaml

from trace_edu.config import ROOT, load_config, set_seed
from trace_edu.retrieval import Chunk, Index, Parent, chunk_document, read_pages, recall_and_mrr

CORPUS, INDEX = ROOT / "corpus", ROOT / "indexes"
LABELS = ROOT / "data" / "retrieval" / "labels.csv"


def documents():
    return yaml.safe_load((ROOT / "config" / "corpus.yaml").read_text(encoding="utf-8"))["documents"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download():
    CORPUS.mkdir(exist_ok=True)
    for d in documents():
        dest = CORPUS / d["file"]
        if not dest.exists() and d.get("url"):
            req = urllib.request.Request(d["url"], headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    body = r.read()
            except OSError as e:
                print(f"FAILED {d['file']}: {e}. Download it by hand into corpus/.")
                continue
            if not body.startswith(b"%PDF"):
                print(f"FAILED {d['file']}: the server did not return a PDF. Download it by hand.")
                continue
            dest.write_bytes(body)
        if dest.exists():
            print(f"{d['file']}: {dest.stat().st_size/1e6:.1f} MB, sha256 {sha(dest)[:16]}")


def load_models(cfg):
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import CrossEncoder, SentenceTransformer
    skip = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.ot", "*.msgpack", "pytorch_model.bin"]
    paths = {k: snapshot_download(cfg[k], ignore_patterns=skip, max_workers=1) for k in ("embedder", "reranker")}
    embedder = SentenceTransformer(paths["embedder"], device="cpu")
    reranker = CrossEncoder(paths["reranker"], device="cpu")

    def embed(texts):
        return embedder.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 100)

    def rerank(query, texts):
        return reranker.predict([(query, t) for t in texts], activation_fn=torch.nn.Identity(),
                                show_progress_bar=False)

    def offsets(text):
        enc = embedder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                 verbose=False)
        return enc["offset_mapping"]

    revisions = {k: p.replace("\\", "/").rsplit("/", 1)[-1] for k, p in paths.items()}
    return embed, rerank, offsets, revisions


def build():
    cfg = load_config()
    embed, _, offsets, revisions = load_models(cfg["retrieval"])
    parents, children, used = [], [], {}
    for d in documents():
        path = CORPUS / d["file"]
        if not path.exists():
            sys.exit(f"Missing corpus/{d['file']}. Run download, or remove its entry.")
        pages = read_pages(path, d.get("skip_pages", []))
        p, c = chunk_document(d["title"], pages, offsets, cfg["chunk_tokens"]["child"],
                              cfg["chunk_tokens"]["parent"])
        print(f"{d['file']}: {len(pages)} pages kept, {len(p)} parents, {len(c)} children")
        parents += p
        children += c
        used[d["file"]] = sha(path)
    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", embed([c.text for c in children]))
    for name, rows in (("parents", parents), ("children", children)):
        (INDEX / f"{name}.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows),
                                             encoding="utf-8")
    digest = sha(INDEX / "children.jsonl")[:16]
    info = {"documents": used, "models": revisions, "chunks_sha256": digest}
    (INDEX / "manifest.json").write_text(json.dumps(info, indent=1))
    print("chunks sha256:", digest)


def load_index():
    cfg = load_config()["retrieval"]
    if not (INDEX / "manifest.json").exists():
        sys.exit("No index. Run: python -m trace_edu.kb build")

    def rows(name, cls):
        with open(INDEX / f"{name}.jsonl", encoding="utf-8") as f:
            return [cls.model_validate_json(line) for line in f]

    embed, rerank, _, _ = load_models(cfg)
    return Index(rows("parents", Parent), rows("children", Chunk), np.load(INDEX / "vectors.npy"),
                 embed, rerank, cfg)


def course_questions():
    """Distinct Mohler question texts, by question id."""
    path = ROOT / "data" / "processed" / "mohler.jsonl"
    seen = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            seen.setdefault(" ".join(r["question"].lower().split()), (r["question_id"], r["question"]))
    return dict(seen.values())


def coverage():
    cfg = load_config()
    index = load_index()
    rows = []
    for qid, q in course_questions().items():
        hits = index.search(q, 1)
        top = hits[0] if hits else {"score": 0.0, "source": "", "page": 0}
        rows.append([qid, q, round(top["score"], 3), top["source"], top["page"]])
    rows.sort(key=lambda r: r[2])
    out = ROOT / "reports" / "corpus_coverage.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "question", "top_score", "source", "page"])
        w.writerows(rows)
    weak = [r for r in rows if r[2] < cfg["theta"]]
    print(f"{len(weak)} of {len(rows)} questions have no passage above theta={cfg['theta']}")
    for r in weak:
        print(f"  {r[0]} ({r[2]}) {r[1]}")
    for q in cfg["retrieval"]["unrelated_queries"]:
        hits = index.search(q, 1)
        print(f"unrelated: top score {hits[0]['score'] if hits else 0:.3f}  {q}")


def label():
    """Write a blank sheet, pooling both methods so neither is favoured. Keeps earlier labels."""
    cfg = load_config()
    r = cfg["retrieval"]
    old = {}
    if LABELS.exists():
        with open(LABELS, encoding="utf-8-sig", newline="") as f:
            old = {(x["query_id"], x["parent_id"]): x["relevant"] for x in csv.DictReader(f)}
    index = load_index()
    questions = course_questions()
    rng = random.Random(cfg["seed"])
    chosen = rng.sample(sorted(questions), r["n_queries"])
    rows = []
    for qid in chosen:
        pool = {h["parent_id"]: h for m in ("hybrid", "dense")
                for h in index.search(questions[qid], r["label_depth"], method=m)}
        ids = sorted(pool)
        rng.shuffle(ids)
        rows += [{"query_id": qid, "question": questions[qid], "parent_id": p,
                  "relevant": old.get((qid, p), ""), "source": pool[p]["source"],
                  "page": pool[p]["page"], "text": pool[p]["text"]} for p in ids]
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    blank = sum(x["relevant"] == "" for x in rows)
    print(f"{LABELS}: {len(chosen)} queries, {len(rows)} rows, {blank} to label")


def evaluate():
    cfg = load_config()
    if not LABELS.exists():
        sys.exit("No labels yet. Run: python -m trace_edu.kb label")
    with open(LABELS, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [x for x in rows if x["relevant"].strip() not in ("0", "1")]
    if bad:
        sys.exit(f"{len(bad)} rows are not labelled 0 or 1. No results until all are.")
    relevant, questions = {}, {}
    for x in rows:
        questions[x["query_id"]] = x["question"]
        relevant.setdefault(x["query_id"], set())
        if x["relevant"].strip() == "1":
            relevant[x["query_id"]].add(x["parent_id"])
    index = load_index()
    out = [["method", "k", "recall", "mrr", "queries"]]
    for method in ("hybrid", "dense"):
        ranked = {q: [h["parent_id"] for h in index.search(t, 10, method=method)]
                  for q, t in questions.items()}
        for k in (3, cfg["k"], 10):
            recall, mrr, n = recall_and_mrr(ranked, relevant, k)
            out.append([method, k, round(recall, 3), round(mrr, 3), n])
    with open(ROOT / "reports" / "retrieval_results.csv", "w", newline="") as f:
        csv.writer(f).writerows(out)
    for row in out:
        print(*row, sep="\t")
    none = sum(not g for g in relevant.values())
    print(f"{none} queries had no relevant passage and are excluded. Recall is over pooled passages.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["download", "build", "search", "coverage", "label", "evaluate"])
    ap.add_argument("query", nargs="?")
    a = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    if a.command == "search":
        if not a.query:
            sys.exit('Usage: python -m trace_edu.kb search "your question"')
        for h in load_index().search(a.query, cfg["k"], cfg["theta"]):
            print(f"{h['score']:.3f}  {h['source']} p.{h['page']}\n  {h['text'][:300]}\n")
    else:
        {"download": download, "build": build, "coverage": coverage,
         "label": label, "evaluate": evaluate}[a.command]()


if __name__ == "__main__":
    main()
