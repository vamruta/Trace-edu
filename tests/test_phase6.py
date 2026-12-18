import pytest

from trace_edu.agents import build_graph
from trace_edu.config import load_config
from trace_edu.llm import LLM
from trace_edu.router import (
    FEATURE_NAMES,
    ITERATIVE_TRIGGERS_V1,
    KEYWORD_ROUTER_LABEL,
    evaluate_policy,
    extract_features,
    keyword_route,
    load_router,
    meta_edu_algo1_route,
    mode_loss,
    oracle_label,
    save_router,
    train_router,
)
from trace_edu.state import OWNS, LogEntry, State


def make_state(
    sid: str,
    mode: str = "single-pass",
    question: str = "What is a stack?",
    answer: str = "A LIFO structure.",
    marks=(4, 4, 4),
    evidence_scores=(0.9, 0.8),
    claim_supports=(0.8, 0.9),
    n_llm_calls: int = 4,
    latency_per_call: float = 2.0,
    tokens_per_call: int = 100,
    max_mark: int = 5,
) -> State:
    evidence = [
        {"text": f"stack queue data structure passage {i}", "score": sc, "source": "book"}
        for i, sc in enumerate(evidence_scores)
    ]
    logs = [
        LogEntry(agent="generator", model="fake", tokens=tokens_per_call, latency=latency_per_call)
        for _ in range(n_llm_calls)
    ]
    return State(
        id=sid,
        question=question,
        reference_answer="R",
        student_answer=answer,
        max_mark=max_mark,
        mode=mode,
        evidence=evidence,
        key_points=["k"],
        samples=[{"mark": m, "reasons": ["r"], "feedback": "f"} for m in marks],
        claims=[
            {"text": f"c{i}", "type": "student", "support": sp, "verifiable": True}
            for i, sp in enumerate(claim_supports)
        ],
        log=logs,
    )


def test_oracle_labels_match_loss_formula_hand_example():
    # Formula: |y_hat - y| / 5 + gamma * (1 - support) + lambda_cost * calls
    # gamma = 0.5, lambda_cost = 0.05, y_true = 5
    # Case 1: single-pass has y_hat=3 (err=2/5=0.4), support=0.2 (0.5*0.8=0.4), calls=4 (0.05*4=0.2) -> loss = 1.0
    #         iterative   has y_hat=5 (err=0.0),     support=1.0 (0.0),         calls=10 (0.5)       -> loss = 0.5
    #         iterative strictly wins -> label = 1
    sp1 = make_state("m:1", mode="single-pass", marks=(3, 3, 3), claim_supports=(0.2,), n_llm_calls=4)
    it1 = make_state("m:1", mode="iterative", marks=(5, 5, 5), claim_supports=(1.0,), n_llm_calls=10)
    assert mode_loss(sp1, 5, gamma=0.5, lambda_cost=0.05) == pytest.approx(1.0)
    assert mode_loss(it1, 5, gamma=0.5, lambda_cost=0.05) == pytest.approx(0.5)
    assert oracle_label(sp1, it1, 5, gamma=0.5, lambda_cost=0.05) == 1

    # Case 2: same accuracy & support, iterative uses more calls -> single-pass wins -> label = 0
    #         single-pass: 0/5 + 0.5*(1-0.8) + 0.05*4 = 0.30
    #         iterative:   0/5 + 0.5*(1-0.8) + 0.05*8 = 0.50
    sp2 = make_state("m:2", mode="single-pass", marks=(4, 4, 4), claim_supports=(0.8,), n_llm_calls=4)
    it2 = make_state("m:2", mode="iterative", marks=(4, 4, 4), claim_supports=(0.8,), n_llm_calls=8)
    assert mode_loss(sp2, 4, gamma=0.5, lambda_cost=0.05) == pytest.approx(0.30)
    assert mode_loss(it2, 4, gamma=0.5, lambda_cost=0.05) == pytest.approx(0.50)
    assert oracle_label(sp2, it2, 4, gamma=0.5, lambda_cost=0.05) == 0

    # Case 3: exact tie -> prefers cheaper single-pass (label = 0)
    sp3 = make_state("m:3", mode="single-pass", marks=(4, 4, 4), claim_supports=(0.5,), n_llm_calls=4)
    it3 = make_state("m:3", mode="iterative", marks=(4, 4, 4), claim_supports=(0.5,), n_llm_calls=4)
    assert oracle_label(sp3, it3, 4, gamma=0.5, lambda_cost=0.05) == 0


def test_saved_router_gives_same_choices_after_reloading(tmp_path):
    sp_states, it_states, labels = [], [], {}
    for i in range(12):
        hard = i % 2 == 1
        q = "How does merge sort achieve worst-case complexity?" if hard else "What is a stack?"
        ans = " ".join(["word"] * (30 if hard else 5))
        ev = (0.35, 0.40) if hard else (0.95, 0.92)
        sp_states.append(
            make_state(
                f"rt:{i}",
                mode="single-pass",
                question=q,
                answer=ans,
                marks=(2, 2, 2) if hard else (5, 5, 5),
                evidence_scores=ev,
                claim_supports=(0.1,) if hard else (0.95,),
                n_llm_calls=4,
            )
        )
        it_states.append(
            make_state(
                f"rt:{i}",
                mode="iterative",
                question=q,
                answer=ans,
                marks=(5, 5, 5),
                evidence_scores=ev,
                claim_supports=(0.95,),
                n_llm_calls=8,
            )
        )
        labels[f"rt:{i}"] = 5

    router = train_router(sp_states, it_states, labels, gamma=0.5, lambda_cost=0.05, seed=42)
    assert router.pipeline is not None and len(extract_features(sp_states[0])) == len(FEATURE_NAMES)

    path = tmp_path / "models" / "learned_router.joblib"
    save_router(router, path)
    reloaded = load_router(path)

    assert reloaded.predict_modes(sp_states) == router.predict_modes(sp_states)
    assert reloaded.predict_proba(sp_states).tolist() == pytest.approx(router.predict_proba(sp_states).tolist())

    # Constant-class fallback also round-trips cleanly.
    const_router = train_router(sp_states[:4:2], it_states[:4:2], {k: labels[k] for k in ("rt:0", "rt:2")},
                                gamma=0.5, lambda_cost=0.05, seed=42)
    assert const_router.constant_class == 0
    cpath = tmp_path / "const.joblib"
    save_router(const_router, cpath)
    assert load_router(cpath).predict_modes(sp_states) == const_router.predict_modes(sp_states)


def test_calibration_and_test_ids_never_appear_in_router_training():
    sp = [make_state("rt:1", mode="single-pass"), make_state("rt:2", mode="single-pass")]
    it = [make_state("rt:1", mode="iterative"), make_state("rt:2", mode="iterative")]
    labels = {"rt:1": 4, "rt:2": 5}
    forbidden = {"cal:1", "test:1"}

    # Clean call succeeds.
    train_router(sp, it, labels, gamma=0.5, lambda_cost=0.05, forbidden_ids=forbidden)

    # Any calibration or test ID in labels raises PermissionError.
    with pytest.raises(PermissionError):
        train_router(sp, it, {**labels, "cal:1": 3}, gamma=0.5, lambda_cost=0.05, forbidden_ids=forbidden)
    with pytest.raises(PermissionError):
        train_router(sp, it, {**labels, "test:1": 3}, gamma=0.5, lambda_cost=0.05, forbidden_ids=forbidden)

    # Any calibration or test ID in states raises PermissionError.
    with pytest.raises(PermissionError):
        train_router(
            sp + [make_state("cal:1", mode="single-pass")],
            it + [make_state("cal:1", mode="iterative")],
            {**labels, "cal:1": 3},
            gamma=0.5,
            lambda_cost=0.05,
            forbidden_ids=forbidden,
        )
    with pytest.raises(PermissionError):
        train_router(
            sp + [make_state("test:1", mode="single-pass")],
            it + [make_state("test:1", mode="iterative")],
            {**labels, "test:1": 3},
            gamma=0.5,
            lambda_cost=0.05,
            forbidden_ids=forbidden,
        )


def test_keyword_router_meta_edu_style_regex_and_word_boundaries():
    # Config trigger list must match frozen ITERATIVE_TRIGGERS_V1 exactly.
    cfg = load_config()
    assert tuple(cfg["router"]["iterative_triggers_v1"]) == ITERATIVE_TRIGGERS_V1
    assert cfg["router"]["keyword_router_label"] == KEYWORD_ROUTER_LABEL == "keyword router (Meta-Edu-style)"

    # Positive matches (case-insensitive, plurals, hyphen variants, UK/US spelling)
    positives = [
        "How does selection sort work?",
        "WHY is a hash table fast on average?",
        "What is the difference between a constructor and a function?",
        "List two advantages of a linked list over an array.",
        "Discuss the trade-offs between BFS and DFS.",
        "Discuss the tradeoffs of recursion.",
        "What is the Big-O complexity of binary search?",
        "What is the worst-case running time of quicksort?",
        "Analyse the amortized cost of dynamic array resizing.",
        "Analyze the steps required to delete a node.",
    ]
    for q in positives:
        assert keyword_route(q) == "iterative", f"Expected iterative for: {q}"

    # Negative matches (including substring traps that word boundaries must reject)
    negatives = [
        "What is a stack?",
        "What does the address (&) operator return?",
        "Show the output of this code snippet.",  # 'how' inside 'show' must NOT trigger
        "What is a function prototype?",
        "Name the access specifiers in C++.",
    ]
    for q in negatives:
        assert keyword_route(q) == "single-pass", f"Expected single-pass for: {q}"


def test_meta_edu_algo1_verbatim():
    # Verbatim substring match against ('quiz', 'mcq', 'assessment', 'exam')
    for s in ("quiz", "Generate an MCQ", "Final Assessment", "Midterm exam prep", "re-examine"):
        assert meta_edu_algo1_route(s) == "iterative"
    for q in (
        "What is a stack?",
        "How does selection sort work?",
        "What is the difference between a constructor and a function?",
    ):
        assert meta_edu_algo1_route(q) == "single-pass"


def test_recalibrate_q_hat_after_freezing_router():
    cfg = {
        "seed": 42,
        "tau": 0.5,
        "alpha": 0.10,
        "conformal": {
            "sigma_base": 0.25,
            "alphas": [0.05, 0.10, 0.20],
            "ece_bins": 10,
            "coverage_flag_margin": 0.03,
        },
    }

    def build_pair(prefix: str, n: int):
        sp, it, labels = [], [], {}
        for i in range(n):
            q = "How does insertion sort work?" if i % 2 == 0 else "What is a queue?"
            sp.append(make_state(f"{prefix}:{i}", mode="single-pass", question=q, marks=(4, 4, 4), n_llm_calls=4))
            it.append(make_state(f"{prefix}:{i}", mode="iterative", question=q, marks=(5, 5, 5), n_llm_calls=9))
            labels[f"{prefix}:{i}"] = 5 if i % 3 else 4
        return (sp, it), labels

    rt_pair, _ = build_pair("rt", 10)
    dev_pair, dev_labels = build_pair("dev", 12)
    cal_pair, cal_labels = build_pair("cal", 25)
    test_pair, test_labels = build_pair("test", 20)

    res = evaluate_policy(
        policy_name=KEYWORD_ROUTER_LABEL,
        route_fn=lambda s: keyword_route(s.question),
        split_pairs={"router_train": rt_pair, "dev": dev_pair, "calibration": cal_pair, "test": test_pair},
        dev_labels=dev_labels,
        cal_labels=cal_labels,
        test_labels=test_labels,
        cfg=cfg,
        all_test_ids=set(test_labels),
    )
    assert res["router"] == "keyword router (Meta-Edu-style)"
    assert res["route_rates"]["test"] == pytest.approx(0.5)
    assert res["test_costs"]["mean_llm_calls"] == pytest.approx(6.5)
    for a_str, chk in res["crepes_cross_check"].items():
        assert chk["abs_diff"] == pytest.approx(0.0, abs=1e-12)


def test_orchestrator_uses_route_fn_and_writes_only_owned_fields(tmp_path):
    def fake(prompt, schema, options):
        if "key_points" in schema["properties"]:
            return '{"key_points": ["a"]}', 1, 1
        return '{"mark": 4, "reasons": ["r"], "feedback": "f"}', 1, 1

    llm = LLM("fake", "d1", fake, tmp_path / "c", tmp_path / "l.jsonl", {})
    graph = build_graph(
        llm,
        lambda q, k, t: [{"text": "p", "score": 0.9, "source": "book"}],
        {"k": 5, "theta": 0.3, "seed": 42, "grade_samples": 3},
        route_fn=lambda s: keyword_route(s.question),
    )
    state_in = State(
        id="m:1",
        question="How does binary search work?",
        reference_answer="R",
        student_answer="A",
        max_mark=5,
    )
    written = {}
    for step in graph.stream(state_in, stream_mode="updates"):
        for name, upd in step.items():
            written[name] = set(upd or {}) - {"log"}
    assert all(written[n] <= OWNS[n] for n in written)
    final = State.model_validate(graph.invoke(state_in))
    assert final.mode == "iterative"
