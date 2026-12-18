"""python -m trace_edu.run [--n 20] [--split dev]"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from trace_edu.agents import GRADE_PROMPT, KEY_PROMPT, build_graph
from trace_edu.config import ROOT, load_config, set_seed
from trace_edu.llm import LLM, ollama_backend, write_atomic
from trace_edu.state import State


def run_items(graph, items, out_dir: Path):
    """One file per finished answer, so a restarted run skips it."""
    states = []
    for n, item in enumerate(items, 1):
        path = out_dir / (item["id"].replace(":", "_") + ".json")
        if path.exists():
            states.append(State.model_validate_json(path.read_text(encoding="utf-8")))
            continue
        keys = ("id", "question", "reference_answer", "student_answer", "max_mark")
        state = State.model_validate(graph.invoke(State(**{k: item[k] for k in keys})))
        write_atomic(path, state.model_dump_json(indent=1))
        states.append(state)
        print(f"{n}/{len(items)} {state.id}: mark {state.y_hat}, "
              f"{sum(e.latency for e in state.log if not e.cached):.0f}s new LLM time")
    return states


def summarise(states, n_answers: int, n_questions: int) -> dict:
    """Latencies include those stored with cached calls, so a rerun projects the same."""
    calls = [e for s in states for e in s.log if e.model]
    unique = {e.prompt_hash: e for e in calls}
    grading_prompts = {e.prompt_hash for s in states for e in s.log
                       if e.model} - set(_key_hashes(states))
    grading = [unique[h] for h in grading_prompts]
    keys = [unique[h] for h in set(_key_hashes(states))]
    per_answer = sum(e.latency for e in grading) / len(states)
    per_question = sum(e.latency for e in keys) / max(len(keys), 1)
    return {
        "answers": len(states),
        "llm_calls": len(unique),
        "tokens": sum(e.tokens for e in unique.values()),
        "malformed_outputs": sum(e.note.startswith("malformed") for e in unique.values()),
        "escalated_on_error": sum(s.error is not None for s in states),
        "no_evidence": sum(not s.evidence for s in states),
        "llm_seconds_per_answer": round(per_answer, 1),
        "projected_hours_full_single_pass":
            round((per_answer * n_answers + per_question * n_questions) / 3600, 1),
    }


def _key_hashes(states):
    """The first generator call(s) of each answer build the key points."""
    for s in states:
        calls = [e for e in s.log if e.agent == "generator" and e.model]
        for e in calls:
            yield e.prompt_hash
            if not e.note.startswith("malformed"):
                break


<<<<<<< HEAD
def load_split_items(split: str, n: int | None = None, cfg: dict | None = None):
    """Load processed Mohler items and deterministically pick the requested split subset."""
    cfg = cfg or load_config()
=======
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--split", default="dev", choices=["dev", "router_train"])
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
>>>>>>> 124135fd0618e3612550e49e15053bc34686be08
    data, splits = ROOT / "data" / "processed" / "mohler.jsonl", ROOT / "data" / "splits" / "mohler.json"
    if not data.exists() or not splits.exists():
        sys.exit("Run python -m trace_edu.prepare --accept-unlicensed first.")
    with open(data, encoding="utf-8") as f:
        items = {r["id"]: r for r in map(json.loads, f)}
<<<<<<< HEAD
    ids = sorted(json.loads(splits.read_text(encoding="utf-8"))[split])
    if n is None:
        eval_splits = cfg.get("data", {}).get("eval_splits") or {}
        n = eval_splits.get(split, len(ids))
    chosen_ids = random.Random(cfg["seed"]).sample(ids, min(n, len(ids)))
    return items, [items[i] for i in chosen_ids]


def setup(n: int | None, split: str, index=None):
    """Shared by the Phase 3, Phase 4, and Phase 5+ commands."""
    cfg = load_config()
    set_seed(cfg["seed"])
    items, chosen = load_split_items(split, n=n, cfg=cfg)

    from trace_edu.kb import INDEX, load_index
    index = index if index is not None else load_index()
=======
    ids = json.loads(splits.read_text(encoding="utf-8"))[args.split]
    chosen = [items[i] for i in random.Random(cfg["seed"]).sample(sorted(ids), args.n)]

    from trace_edu.kb import INDEX, load_index
    index = load_index()
>>>>>>> 124135fd0618e3612550e49e15053bc34686be08
    llm_cfg = cfg["llm"]
    digest, call = ollama_backend(llm_cfg["model"], llm_cfg["think"])
    options = {"num_ctx": llm_cfg["num_ctx"], "temperature": llm_cfg["temperature"],
               "num_predict": cfg["pipeline"]["num_predict"]}
    llm = LLM(llm_cfg["model"], digest, call, ROOT / "cache" / "llm",
              ROOT / "logs" / "llm_calls.jsonl", options, cfg["pipeline"]["retries"])

    # Results are reused only if the model, prompts, settings and index are all unchanged.
    stamp = json.dumps([digest, KEY_PROMPT, GRADE_PROMPT, options, cfg["k"], cfg["theta"],
                        cfg["seed"], cfg["grade_samples"], cfg["pipeline"],
                        (INDEX / "manifest.json").read_text()])
    out_dir = ROOT / "cache" / "runs" / hashlib.sha256(stamp.encode()).hexdigest()[:12]
<<<<<<< HEAD

    return cfg, items, chosen, build_graph(llm, index.search, cfg), llm, out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--split", default="dev", choices=["dev", "router_train", "calibration", "test"])
    args = ap.parse_args()
    cfg, items, chosen, graph, llm, out_dir = setup(args.n, args.split)
    states = run_items(graph, chosen, out_dir)
=======
    states = run_items(build_graph(llm, index.search, cfg), chosen, out_dir)
>>>>>>> 124135fd0618e3612550e49e15053bc34686be08

    summary = summarise(states, len(items), len({r["question_id"] for r in items.values()}))
    report = ROOT / "reports" / "phase3_run.json"
    write_atomic(report, json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"traces: {out_dir}\ncall log: {ROOT / 'logs' / 'llm_calls.jsonl'}")


if __name__ == "__main__":
    main()
