import math

import numpy as np
import pytest

from trace_edu.agents import build_graph
from trace_edu.conformal import (
    calibrate,
    compute_sigma,
    conformal_quantile,
    cross_check_crepes,
    expected_calibration_error,
    fit_correctness_model,
    fit_uncertainty_weights,
    grade_state,
    predict_set,
)
from trace_edu.llm import LLM
from trace_edu.state import OWNS, State


def make_state(
    sid: str,
    marks=(4, 4, 4),
    evidence_scores=(0.9, 0.8),
    claim_supports=(0.8, 0.9),
    error=None,
    max_mark=5,
) -> State:
    return State(
        id=sid,
        question="Q?",
        reference_answer="R",
        student_answer="A",
        max_mark=max_mark,
        mode="single-pass",
        evidence=[{"text": f"p{i}", "score": sc, "source": "book"} for i, sc in enumerate(evidence_scores)],
        key_points=["k"],
        samples=[{"mark": m, "reasons": ["r"], "feedback": "f"} for m in marks],
        error=error,
        claims=[{"text": f"c{i}", "type": "student", "support": sp, "verifiable": True}
                for i, sp in enumerate(claim_supports)],
    )


def test_q_hat_matches_hand_example_and_crepes():
    # 9 scores: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0]
    # For alpha=0.20: ceil((9 + 1) * 0.80) = 8 -> 8th smallest = 2.0
    # For alpha=0.10: ceil((9 + 1) * 0.90) = 9 -> 9th smallest = 3.0
    # For alpha=0.05: ceil((9 + 1) * 0.95) = 10 > 9 -> inf
    scores = [1.5, 0.0, 3.0, 0.4, 0.8, 2.0, 0.2, 1.0, 0.6]
    assert conformal_quantile(scores, 0.20) == pytest.approx(2.0)
    assert conformal_quantile(scores, 0.10) == pytest.approx(3.0)
    assert math.isinf(conformal_quantile(scores, 0.05))

    # Cross-check against crepes on n=50 calibration states across alpha in {0.05, 0.10, 0.20}.
    rng = np.random.default_rng(42)
    states, labels = [], {}
    for i in range(50):
        m = int(rng.integers(0, 6))
        y = int(rng.integers(0, 6))
        states.append(make_state(
            f"c:{i}",
            marks=(m, max(0, m - 1), min(5, m + 1)),
            evidence_scores=(float(rng.uniform(0.3, 1.0)),),
            claim_supports=(float(rng.uniform(0.1, 1.0)),),
        ))
        labels[f"c:{i}"] = y
    weights = (0.6, 0.4, 0.3)
    for alpha in (0.05, 0.10, 0.20):
        q_own, _ = calibrate(states, labels, weights, alpha)
        q_crepes = cross_check_crepes(states, labels, weights, alpha)
        assert q_own == pytest.approx(q_crepes, abs=1e-12)


def test_exchangeable_synthetic_coverage_over_100_trials():
    rng = np.random.default_rng(123)
    alpha = 0.10
    n_cal, n_test, n_trials = 200, 200, 100
    coverages = []
    for _ in range(n_trials):
        # Exchangeable draws of (y_true, y_hat, sigma)
        total = n_cal + n_test
        y_true = rng.integers(0, 6, size=total)
        noise = rng.choice([-2, -1, 0, 0, 0, 1, 2], size=total)
        y_hat = np.clip(y_true + noise, 0, 5)
        sigma = rng.uniform(0.3, 1.2, size=total)

        cal_scores = np.abs(y_hat[:n_cal] - y_true[:n_cal]) / sigma[:n_cal]
        q_hat = conformal_quantile(cal_scores, alpha)

        covered = []
        for yh, yt, sig in zip(y_hat[n_cal:], y_true[n_cal:], sigma[n_cal:]):
            _, pset = predict_set(int(yh), float(sig), q_hat, max_mark=5)
            covered.append(int(yt) in pset)
        coverages.append(float(np.mean(covered)))

    mean_cov = float(np.mean(coverages))
    # Standard error over 100 trials of n=200 is ~0.002; require >= 1 - alpha - 0.01
    assert mean_cov >= (1.0 - alpha) - 0.01


def test_release_rule_one_mark_empty_multiple_and_no_evidence():
    w = (0.0, 0.0, 0.0)  # sigma = 0.25

    # Half-width = q_hat * 0.25 = 0.4 -> [3.6, 4.4] -> prediction_set = [4] -> release
    s_one = grade_state(make_state("a:1", marks=(4, 4, 4)), w, q_hat=1.6)
    assert s_one.prediction_set == [4] and s_one.decision == "release"

    # Half-width = 1.2 -> [2.8, 5.2] -> [3, 4, 5] -> multiple marks -> escalate
    s_multi = grade_state(make_state("a:2", marks=(4, 4, 4)), w, q_hat=4.8)
    assert s_multi.prediction_set == [3, 4, 5] and s_multi.decision == "escalate"

    # Empty prediction set (e.g., negative half-width impossible normally, or error state) -> escalate
    s_err = grade_state(make_state("a:3", marks=(4, 4, 4), error="malformed"), w, q_hat=1.6)
    assert s_err.prediction_set == [] and s_err.decision == "escalate"
    # Direct empty set via negative q_hat edge case:
    s_empty = grade_state(make_state("a:4", marks=(4, 4, 4)), w, q_hat=-1.0)
    assert s_empty.prediction_set == [] and s_empty.decision == "escalate"

    # No evidence passed theta -> c_R = 0 and MUST escalate even if prediction_set has 1 mark
    s_no_ev = grade_state(make_state("a:5", marks=(4, 4, 4), evidence_scores=()), w, q_hat=1.6)
    assert s_no_ev.prediction_set == [4] and s_no_ev.decision == "escalate"


def test_calibration_cannot_read_test_labels():
    cal_states = [make_state("cal:1", marks=(4, 4, 4)), make_state("cal:2", marks=(3, 3, 3))]
    cal_labels = {"cal:1": 4, "cal:2": 3}
    test_ids = {"test:1", "test:2"}

    # Clean calibration works when test IDs are absent.
    q_hat, scores = calibrate(cal_states, cal_labels, (0.5, 0.5, 0.5), 0.10, forbidden_ids=test_ids)
    assert len(scores) == 2 and q_hat >= 0.0

    # Passing any test label into cal_labels MUST raise PermissionError.
    with pytest.raises(PermissionError):
        calibrate(cal_states, {**cal_labels, "test:1": 5}, (0.5, 0.5, 0.5), 0.10, forbidden_ids=test_ids)

    # Passing a test state into cal_states MUST raise PermissionError.
    with pytest.raises(PermissionError):
        calibrate(cal_states + [make_state("test:1")], {**cal_labels, "test:1": 5},
                  (0.5, 0.5, 0.5), 0.10, forbidden_ids=test_ids)

    # Same protection for fitting weights and logistic model on dev.
    with pytest.raises(PermissionError):
        fit_uncertainty_weights(cal_states, {**cal_labels, "test:2": 1}, forbidden_ids=test_ids)
    with pytest.raises(PermissionError):
        fit_correctness_model(cal_states, {**cal_labels, "test:2": 1}, (0.5, 0.5, 0.5), forbidden_ids=test_ids)


def test_fit_weights_nonnegative_and_ece():
    dev_states = [
        make_state("d:1", marks=(5, 5, 5), evidence_scores=(0.95,), claim_supports=(0.95,)),
        make_state("d:2", marks=(2, 4, 5), evidence_scores=(0.40,), claim_supports=(0.20,)),
        make_state("d:3", marks=(3, 3, 4), evidence_scores=(0.70,), claim_supports=(0.60,)),
        make_state("d:4", marks=(1, 3, 5), evidence_scores=(0.30,), claim_supports=(0.10,)),
    ]
    dev_labels = {"d:1": 5, "d:2": 2, "d:3": 3, "d:4": 5}
    w = fit_uncertainty_weights(dev_states, dev_labels)
    assert len(w) == 3 and all(val >= 0.0 for val in w)
    assert all(compute_sigma(s, w) >= 0.25 for s in dev_states)

    # Ablation with w2 = 0
    w_abl = fit_uncertainty_weights(dev_states, dev_labels, zero_indices=(1,))
    assert w_abl[1] == 0.0 and all(val >= 0.0 for val in w_abl)

    # Logistic correctness model + ECE sanity check
    clf = fit_correctness_model(dev_states, dev_labels, w)
    probs = clf.predict_proba([[compute_sigma(s, w)] for s in dev_states])[:, 1]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert expected_calibration_error([0.0, 1.0, 0.0, 1.0], [0, 1, 0, 1]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9, 0.9, 0.9, 0.9], [0, 0, 0, 0]) == pytest.approx(0.9)


def test_grader_in_langgraph_writes_only_owned_fields(tmp_path):
    def fake(prompt, schema, options):
        if "key_points" in schema["properties"]:
            return '{"key_points": ["a"]}', 1, 1
        return '{"mark": 4, "reasons": ["r"], "feedback": "f"}', 1, 1

    llm = LLM("fake", "d1", fake, tmp_path / "c", tmp_path / "l.jsonl", {})
    graph = build_graph(
        llm,
        lambda q, k, t: [{"text": "p", "score": 0.9, "source": "book"}],
        {"k": 5, "theta": 0.3, "seed": 42, "grade_samples": 3},
        grader_params={"weights": (0.0, 0.0, 0.0), "q_hat": 1.6, "base": 0.25},
    )
    written = {}
    for step in graph.stream(
        State(id="m:1", question="Q?", reference_answer="R", student_answer="A", max_mark=5),
        stream_mode="updates",
    ):
        for name, upd in step.items():
            written[name] = set(upd or {}) - {"log"}
    assert all(written[n] <= OWNS[n] for n in written)
    final = State.model_validate(
        graph.invoke(State(id="m:1", question="Q?", reference_answer="R", student_answer="A", max_mark=5))
    )
    assert final.prediction_set == [4] and final.decision == "release" and final.sigma == 0.25
