import json

import pytest

from trace_edu.agents import build_graph
from trace_edu.config import load_config
from trace_edu.llm import LLM, ollama_backend
from trace_edu.run import run_items, summarise
from trace_edu.state import OWNS, State

CFG = {"k": 5, "theta": 0.3, "seed": 42, "grade_samples": 3}


class Fake:
    def __init__(self, bad=False, stop_after=None):
        self.calls, self.bad, self.stop_after = [], bad, stop_after

    def __call__(self, prompt, schema, options):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append((prompt, options["seed"]))
        if "key_points" in schema["properties"]:
            return json.dumps({"key_points": ["a"]}), 10, 5
        if self.bad:
            return "not json", 10, 5
        return json.dumps({"mark": 4, "reasons": ["r"], "feedback": "f"}), 10, 5


def search(question, k, theta):
    return [{"text": "passage", "score": 0.9, "source": "book"}]


def make(tmp_path, fake):
    llm = LLM("fake", "d1", fake, tmp_path / "cache", tmp_path / "log.jsonl", {}, retries=2)
    return build_graph(llm, search, CFG)


def item(i):
    return {"id": f"m:{i}", "question": "Q?", "reference_answer": "R",
            "student_answer": f"answer {i}", "max_mark": 5}


def test_agents_write_only_their_fields(tmp_path):
    written = {}
    for step in make(tmp_path, Fake()).stream(State(**item(1)), stream_mode="updates"):
        for name, update in step.items():
            written[name] = set(update or {}) - {"log"}
    assert list(written) == list(OWNS)
    assert all(written[n] <= OWNS[n] for n in written)


def test_normal_path(tmp_path):
    (s,) = run_items(make(tmp_path, Fake()), [item(1)], tmp_path / "out")
    assert (s.mode, s.y_hat, s.decision, len(s.samples)) == ("single-pass", 4, "escalate", 3)
    assert {e.agent for e in s.log} == set(OWNS)


def test_malformed_is_retried_twice_then_escalated(tmp_path):
    fake = Fake(bad=True)
    (s,) = run_items(make(tmp_path, fake), [item(1)], tmp_path / "out")
    assert len(fake.calls) == 1 + 3 and len({seed for _, seed in fake.calls[1:]}) == 3
    assert s.decision == "escalate" and s.y_hat is None and "malformed" in s.error
    assert sum(e.note.startswith("malformed") for e in s.log) == 3


def test_restart_repeats_no_llm_call(tmp_path):
    items = [item(i) for i in range(10)]
    first = Fake(stop_after=17)
    with pytest.raises(KeyboardInterrupt):
        run_items(make(tmp_path, first), items, tmp_path / "out")
    second = Fake()
    states = run_items(make(tmp_path, second), items, tmp_path / "out")
    calls = first.calls + second.calls
    assert len(calls) == len(set(calls)) == 1 + 10 * 3
    summary = summarise(states, 100, 5)
    assert summary["answers"] == 10 and summary["llm_calls"] == 31


@pytest.mark.live
def test_one_answer_with_real_llm(tmp_path):
    cfg = load_config()
    digest, call = ollama_backend(cfg["llm"]["model"], cfg["llm"]["think"])
    llm = LLM(cfg["llm"]["model"], digest, call, tmp_path / "c", tmp_path / "l.jsonl",
              {"num_ctx": 8192, "temperature": 0.7, "num_predict": 1024})
    graph = build_graph(llm, search, cfg)
    s = State.model_validate(graph.invoke(State(**item(1))))
    assert s.error is None and len(s.samples) == 3
