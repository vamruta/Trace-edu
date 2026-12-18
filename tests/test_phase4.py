import json

import pytest

from trace_edu.config import load_config
from trace_edu.llm import LLM
from trace_edu.state import State
from trace_edu.verify import Scorer, build_verify_graph, load_minicheck, summarise

CFG = {"seed": 42, "tau": 0.5, "rounds_T": 2, "grade_samples": 3}


def fake_llm(prompt, schema, options):
    props = schema["properties"]
    if "claims" in props:
        return json.dumps({"claims": [
            {"text": "good claim", "type": "student", "verifiable": True},
            {"text": "bad claim", "type": "course", "verifiable": True},
            {"text": "a point is missing", "type": "student", "verifiable": False}]}), 1, 1
    if "text" in props:
        return json.dumps({"text": "still bad claim"}), 1, 1
    return json.dumps({"mark": 3, "reasons": ["r"], "feedback": "f"}), 1, 1


def answer():
    return State(id="m:1", question="Q", reference_answer="R", student_answer="A", max_mark=5,
                 evidence=[{"text": "P", "score": 0.9, "source": "s"}], key_points=["k"],
                 samples=[{"mark": 4, "reasons": ["r"], "feedback": "f"}] * 3)


def run(tmp_path, mode, events):
    def load():
        events.append("load")
        return (lambda d, c: [0.1 if "bad" in x else 0.9 for x in c]), lambda: events.append("close")

    llm = LLM("fake", "d", fake_llm, tmp_path / "c", tmp_path / "l", {})
    scorer = Scorer(load, lambda: events.append("unload"), tmp_path / "v", "fake")
    graph = build_verify_graph(llm, scorer, lambda: [answer()], CFG, mode)
    return graph.invoke({"states": [], "round": 0})


def test_single_pass_records_support_and_rewrites_nothing(tmp_path):
    events = []
    out = run(tmp_path, "single-pass", events)
    (s,) = out["states"]
    assert [c.support for c in s.claims] == [0.9, 0.1, None] and out["round"] == 0
    assert s.y_hat == 4 and summarise([s], 0.5, 0)["claim_support_rate"] == 0.5
    assert events == ["unload", "load", "close"]


def test_iterative_keeps_supported_claims_and_stops_at_t(tmp_path):
    events = []
    out = run(tmp_path, "iterative", events)
    (s,) = out["states"]
    assert out["round"] == CFG["rounds_T"]
    assert s.claims[0].text == "good claim" and s.claims[1].text == "still bad claim"
    assert s.claims[2].text == "a point is missing"
    assert s.y_hat == 3 and s.mode == "iterative"
    assert all(events[i - 1] == "unload" for i, e in enumerate(events) if e == "load")


def test_cached_scores_load_no_model(tmp_path):
    run(tmp_path, "single-pass", [])
    events = []
    run(tmp_path, "single-pass", events)
    assert events == []


@pytest.mark.live
def test_minicheck_sides_of_tau():
    tau = load_config()["tau"]
    doc = ("The student was asked: What is a stack?\n"
           "The student answered: A structure where the last item added is removed first.")
    claims = ["The student says the last item added to a stack is removed first.",
              "The student says the first item added to a stack is removed first.",
              "The student says a binary tree has at most two children per node."]
    score, close = load_minicheck(load_config()["verifier"]["model"])
    try:
        supported, contradicted, unrelated = score([doc] * 3, claims)
    finally:
        close()
    print(supported, contradicted, unrelated)
    assert supported >= tau and contradicted < tau and unrelated < tau
