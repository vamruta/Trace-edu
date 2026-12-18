import json
import random

import pytest

from trace_edu.agents import build_graph
from trace_edu.feedback import (
    FeedbackStore,
    draw_audit_ids,
    partition_into_rounds,
    recompute_calibration,
    simulate_feedback_loop,
)
from trace_edu.llm import LLM
from trace_edu.router import train_router
from trace_edu.state import OWNS, LogEntry, State


def make_state(
    sid: str,
    mode: str = "single-pass",
    question: str = "What is a stack?",
    answer: str = "LIFO structure",
    marks=(4, 4, 4),
    evidence_scores=(0.9, 0.85),
    claim_supports=(0.9, 0.85),
    n_llm_calls: int = 4,
    max_mark: int = 5,
) -> State:
    return State(
        id=sid,
        question=question,
        reference_answer="R",
        student_answer=answer,
        max_mark=max_mark,
        mode=mode,
        evidence=[
            {"text": f"stack tree queue passage {i}", "score": sc, "source": "book"}
            for i, sc in enumerate(evidence_scores)
        ],
        key_points=["k"],
        samples=[{"mark": m, "reasons": ["r"], "feedback": "f"} for m in marks],
        claims=[
            {"text": f"c{i}", "type": "student", "support": sp, "verifiable": True}
            for i, sp in enumerate(claim_supports)
        ],
        log=[
            LogEntry(agent="generator", model="fake", tokens=100, latency=1.5)
            for _ in range(n_llm_calls)
        ],
    )


def synthetic_splits():
    cfg = {
        "seed": 42,
        "alpha": 0.10,
        "tau": 0.5,
        "gamma": 0.5,
        "lambda_cost": 0.05,
        "audit_fraction": 0.10,
        "conformal": {
            "sigma_base": 0.25,
            "alphas": [0.05, 0.10, 0.20],
            "ece_bins": 10,
            "coverage_flag_margin": 0.03,
        },
        "feedback": {
            "initial_calibration_n": 20,
            "n_rounds": 4,
            "retrain_every_round": True,
        },
    }

    def build_split(prefix: str, n: int):
        sp, it, labels = [], [], {}
        for i in range(n):
            hard = i % 3 == 0
            q = "How does merge sort achieve worst-case complexity?" if hard else "What is a stack?"
            ans = " ".join(["word"] * (25 if hard else 6))
            ev = (0.4, 0.45) if hard else (0.95, 0.92)
            # Single-pass errs on hard items; iterative corrects them at higher call cost.
            sp.append(
                make_state(
                    f"{prefix}:{i}",
                    mode="single-pass",
                    question=q,
                    answer=ans,
                    marks=(2, 3, 4) if hard else (4, 4, 4),
                    evidence_scores=ev,
                    claim_supports=(0.2,) if hard else (0.95,),
                    n_llm_calls=4,
                )
            )
            it.append(
                make_state(
                    f"{prefix}:{i}",
                    mode="iterative",
                    question=q,
                    answer=ans,
                    marks=(4, 4, 4),
                    evidence_scores=ev,
                    claim_supports=(0.95,),
                    n_llm_calls=8,
                )
            )
            labels[f"{prefix}:{i}"] = 5 if (i % 5 == 0) else 4
        return (sp, it), labels

    rt_pair, rt_labels = build_split("rt", 18)
    dev_pair, dev_labels = build_split("dev", 18)
    cal_pair, cal_labels = build_split("cal", 30)
    test_pair, test_labels = build_split("test", 40)
    return cfg, rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels


def test_audit_sample_independent_of_release_decision():
    # Partition 20 IDs arbitrarily into 10 released and 10 escalated.
    released = {f"r:{i}" for i in range(10)}
    escalated = {f"e:{i}" for i in range(10)}
    all_ids = sorted(released | escalated)
    rng = random.Random(42)

    rel_hits, esc_hits = 0, 0
    trials = 1000
    for _ in range(trials):
        audited = draw_audit_ids(all_ids, audit_fraction=0.10, rng=rng)
        assert len(audited) == 2
        rel_hits += len(audited & released)
        esc_hits += len(audited & escalated)

    rel_rate = rel_hits / (trials * len(released))
    esc_rate = esc_hits / (trials * len(escalated))
    assert rel_rate == pytest.approx(0.10, abs=0.015)
    assert esc_rate == pytest.approx(0.10, abs=0.015)
    assert abs(rel_rate - esc_rate) < 0.015
    assert draw_audit_ids(all_ids, 0.0, rng) == set()


def test_no_escalated_only_label_reaches_q_hat(tmp_path):
    cfg, rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels = synthetic_splits()

    # Run with retrain_every_round=False so we can also test exact q_hat invariance to escalated-only labels.
    ckpt_a = tmp_path / "run_a"
    rep_a = simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        cfg=cfg, retrain_every_round=False, checkpoint_dir=ckpt_a,
    )
    assert rep_a["invariants"]["no_escalated_only_label_reached_q_hat"] is True

    # Inspect checkpoints: escalated-only IDs appear in router_train_ids_after, NEVER in cal_ids_after.
    all_esc_only = set()
    for r in range(1, rep_a["n_rounds"] + 1):
        ck = json.loads((ckpt_a / f"round_{r}.json").read_text(encoding="utf-8"))
        esc_only = set(ck["escalated_only_ids"])
        all_esc_only |= esc_only
        assert set(ck["cal_ids_after"]).isdisjoint(all_esc_only)
        assert esc_only <= set(ck["router_train_ids_after"])
    assert len(all_esc_only) > 0  # sanity: test fixture actually produced escalated-only items

    # Corrupt every escalated-only label massively; q_hat_after must remain identical in every round.
    corrupted_test_labels = {
        sid: (0 if sid in all_esc_only else y) for sid, y in test_labels.items()
    }
    rep_b = simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, corrupted_test_labels,
        cfg=cfg, retrain_every_round=False,
    )
    assert [r["q_hat_after"] for r in rep_a["rounds"]] == [r["q_hat_after"] for r in rep_b["rounds"]]

    # Directly passing an escalated-only ID into recompute_calibration MUST raise PermissionError.
    sp_by_id = {s.id: s for pair in (rt_pair, dev_pair, cal_pair, test_pair) for s in pair[0]}
    it_by_id = {s.id: s for pair in (rt_pair, dev_pair, cal_pair, test_pair) for s in pair[1]}
    router = train_router(rt_pair[0], rt_pair[1], rt_labels, gamma=0.5, lambda_cost=0.05, seed=42)
    leaked_id = sorted(all_esc_only)[0]
    with pytest.raises(PermissionError):
        recompute_calibration(
            router=router,
            dev_pair=dev_pair,
            dev_labels=dev_labels,
            sp_by_id=sp_by_id,
            it_by_id=it_by_id,
            cal_ids=list(cal_labels)[:10] + [leaked_id],
            cal_labels={**cal_labels, leaked_id: test_labels[leaked_id]},
            alpha=0.10,
            cfg=cfg,
            forbidden_cal_ids=all_esc_only,
        )


def test_router_retraining_triggers_q_hat_recomputation(tmp_path):
    cfg, rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels = synthetic_splits()
    ckpt_dir = tmp_path / "ckpts"

    rep = simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        cfg=cfg, retrain_every_round=True, checkpoint_dir=ckpt_dir,
    )
    assert rep["invariants"]["no_escalated_only_label_reached_q_hat"] is True
    assert rep["invariants"]["every_router_retrain_recomputed_q_hat"] is True
    assert rep["n_rounds"] == 4

    for r in rep["rounds"]:
        assert r["router_retrained"] is True
        assert r["q_hat_recomputed"] is True
        assert r["crepes_abs_diff"] == pytest.approx(0.0, abs=1e-12)
        assert r["cal_size_after"] == r["cal_size_before"] + r["n_audit"]
        assert r["router_train_size_after"] >= r["router_train_size_before"] + r["n_audit"]


def test_round_graded_before_labels_revealed():
    cfg, rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels = synthetic_splits()
    rounds = partition_into_rounds(sorted(test_labels), n_rounds=4, seed=cfg["seed"])
    round2_ids = set(rounds[1])

    rep_orig = simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        cfg=cfg, retrain_every_round=True,
    )
    # Flip ONLY Round 2 labels. Rounds 1 and 2 must be graded identically BEFORE Round 2 labels are seen!
    mutated = {sid: (0 if sid in round2_ids else y) for sid, y in test_labels.items()}
    rep_mut = simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, mutated,
        cfg=cfg, retrain_every_round=True,
    )

    assert rep_orig["rounds"][0] == rep_mut["rounds"][0]
    r2_orig, r2_mut = rep_orig["rounds"][1], rep_mut["rounds"][1]
    assert r2_orig["q_hat_before"] == r2_mut["q_hat_before"]
    assert r2_orig["n_escalated"] == r2_mut["n_escalated"]
    assert r2_orig["round_metrics"]["n_released"] == r2_mut["round_metrics"]["n_released"]
    assert r2_orig["round_metrics"]["iter_rate"] == r2_mut["round_metrics"]["iter_rate"]
    assert r2_orig["round_metrics"]["avg_set_size"] == r2_mut["round_metrics"]["avg_set_size"]


def test_round_checkpoints_and_feedback_agent_ownership(tmp_path):
    cfg, rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels = synthetic_splits()
    ckpt_dir = tmp_path / "feedback_ckpts"
    simulate_feedback_loop(
        rt_pair, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        cfg=cfg, checkpoint_dir=ckpt_dir,
    )
    for r in range(1, 5):
        p = ckpt_dir / f"round_{r}.json"
        assert p.exists()
        ck = json.loads(p.read_text(encoding="utf-8"))
        for key in ("round", "audit_ids", "escalated_only_ids", "cal_ids_after", "q_hat_before", "q_hat_after"):
            assert key in ck

    # FeedbackStore raises PermissionError if an escalated-only ID was somehow already in cal_ids.
    store = FeedbackStore(["c:1"], {"c:1": 4}, ["r:1"], {"r:1": 4})
    with pytest.raises(PermissionError):
        store.add_round_feedback(audit_ids=set(), escalated_ids={"c:1"}, round_labels={"c:1": 4})

    # Feedback hook in LangGraph writes only OWNS["feedback"] (empty set + log entry).
    recorded = []

    def fake(prompt, schema, options):
        if "key_points" in schema["properties"]:
            return '{"key_points": ["a"]}', 1, 1
        return '{"mark": 4, "reasons": ["r"], "feedback": "f"}', 1, 1

    llm = LLM("fake", "d1", fake, tmp_path / "c", tmp_path / "l.jsonl", {})
    graph = build_graph(
        llm,
        lambda q, k, t: [{"text": "p", "score": 0.9, "source": "book"}],
        {"k": 5, "theta": 0.3, "seed": 42, "grade_samples": 3},
        feedback_fn=lambda s: (recorded.append(s.id), f"logged:{s.decision}")[1],
    )
    state_in = State(id="m:1", question="Q?", reference_answer="R", student_answer="A", max_mark=5)
    written = {}
    for step in graph.stream(state_in, stream_mode="updates"):
        for name, upd in step.items():
            written[name] = set(upd or {}) - {"log"}
    assert all(written[n] <= OWNS[n] for n in written)
    assert recorded == ["m:1"]
