"""Phase 7: bias-free feedback loop simulation over test rounds.

  python -m trace_edu.feedback simulate
  python -m trace_edu.feedback simulate --alpha 0.10 --initial-cal 50 --rounds 5

Protocol (Spec Sections 3.4 & 8):
- Start from an initial subset of calibration answers (50 on the 90-item reduced split;
  200 on the full 700-item split) and the frozen Phase 6 router.
- Process the test split in disjoint rounds. Grade each round BEFORE revealing any of its
  labels.
- Draw a 10% random audit sample independently of the release decision.
- Only calibration labels and random-audit labels update q_hat. Escalated-only labels may
  train the router but NEVER reach q_hat.
- After every router retrain, recompute q_hat using outputs from the new router over the
  cached (single-pass, iterative) calibration + audit states (zero new LLM calls).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from trace_edu.config import ROOT, load_config, set_seed
from trace_edu.conformal import (
    conformal_quantile,
    cross_check_crepes,
    expected_calibration_error,
    fit_correctness_model,
    fit_uncertainty_weights,
    grade_state,
    load_split_labels,
    nonconformity_scores,
)
from trace_edu.llm import write_atomic
from trace_edu.router import (
    LearnedRouter,
    _load_split_pair,
    load_router,
    route_split_states,
    summarize_costs_and_support,
    train_router,
)
from trace_edu.state import State


def draw_audit_ids(
    round_ids: Sequence[str],
    audit_fraction: float,
    rng: random.Random,
) -> set[str]:
    """Draw a uniform random audit subset using ONLY answer IDs (independent of release decision)."""
    if not (0.0 <= audit_fraction <= 1.0):
        raise ValueError(f"audit_fraction must be in [0, 1], got {audit_fraction}")
    ordered = sorted(round_ids)
    if not ordered or audit_fraction == 0.0:
        return set()
    if audit_fraction == 1.0:
        return set(ordered)
    k = max(1, round(len(ordered) * audit_fraction))
    return set(rng.sample(ordered, min(k, len(ordered))))


def partition_into_rounds(ids: Sequence[str], n_rounds: int, seed: int) -> list[list[str]]:
    """Deterministically shuffle ids and partition into n_rounds disjoint chunks."""
    if n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1, got {n_rounds}")
    ordered = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    base, rem = divmod(len(ordered), n_rounds)
    rounds, start = [], 0
    for i in range(n_rounds):
        size = base + (1 if i < rem else 0)
        if size > 0:
            rounds.append(ordered[start : start + size])
        start += size
    return rounds


class FeedbackStore:
    """Tracks calibration and router-training label pools while preventing selection bias."""

    def __init__(
        self,
        initial_cal_ids: Sequence[str],
        initial_cal_labels: Mapping[str, int],
        initial_rt_ids: Sequence[str],
        initial_rt_labels: Mapping[str, int],
    ):
        self.cal_ids: list[str] = list(initial_cal_ids)
        self.cal_labels: dict[str, int] = {sid: int(initial_cal_labels[sid]) for sid in self.cal_ids}
        self.router_train_ids: list[str] = list(initial_rt_ids)
        self.router_train_labels: dict[str, int] = {
            sid: int(initial_rt_labels[sid]) for sid in self.router_train_ids
        }
        self.escalated_only_ids: set[str] = set()

    def add_round_feedback(
        self,
        audit_ids: set[str],
        escalated_ids: set[str],
        round_labels: Mapping[str, int],
    ) -> set[str]:
        """Update pools after a round's labels are revealed.

        - Random-audit labels update BOTH cal_labels (for q_hat) and router_train_labels.
        - Escalated-only labels update ONLY router_train_labels and NEVER cal_labels.
        Returns the round's escalated_only IDs.
        """
        escalated_only = set(escalated_ids) - set(audit_ids)
        self.escalated_only_ids |= escalated_only

        cal_seen = set(self.cal_ids)
        for sid in sorted(audit_ids):
            if sid not in cal_seen:
                self.cal_ids.append(sid)
                self.cal_labels[sid] = int(round_labels[sid])
                cal_seen.add(sid)

        rt_seen = set(self.router_train_ids)
        for sid in sorted(set(audit_ids) | set(escalated_ids)):
            if sid not in rt_seen:
                self.router_train_ids.append(sid)
                self.router_train_labels[sid] = int(round_labels[sid])
                rt_seen.add(sid)

        # Hard invariant: no escalated-only label may ever appear in calibration.
        leaked = (set(self.cal_ids) | set(self.cal_labels)) & self.escalated_only_ids
        if leaked:
            raise PermissionError(
                f"Selection bias violation: escalated-only IDs reached calibration: {sorted(leaked)[:3]}"
            )
        return escalated_only


def _metrics_from_graded(
    graded: Sequence[State],
    labels: Mapping[str, int],
    alpha: float,
    tau: float,
    correctness_model=None,
    ece_bins: int = 10,
    flag_margin: float = 0.03,
) -> dict:
    """Compute coverage, escalation, released-error, accuracy, and cost metrics on graded states."""
    n = len(graded)
    y_true = [int(labels[s.id]) for s in graded]
    covered = [y in (s.prediction_set or []) for s, y in zip(graded, y_true)]
    emp_cov = float(np.mean(covered)) if n else 0.0
    target_cov = 1.0 - alpha
    flagged = emp_cov < (target_cov - flag_margin)

    released_pairs = [
        (s.y_hat, y)
        for s, y in zip(graded, y_true)
        if s.decision == "release" and s.y_hat is not None
    ]
    n_rel = len(released_pairs)
    release_rate = n_rel / n if n else 0.0
    escalation_rate = 1.0 - release_rate

    if n_rel > 0:
        rel_exact_err = float(np.mean([yh != y for yh, y in released_pairs]))
        rel_mae = float(np.mean([abs(yh - y) for yh, y in released_pairs]))
        rel_within_1 = float(np.mean([abs(yh - y) <= 1 for yh, y in released_pairs]))
    else:
        rel_exact_err = None
        rel_mae = None
        rel_within_1 = None

    valid_pairs = [(s, y) for s, y in zip(graded, y_true) if s.y_hat is not None]
    yv_pred = [s.y_hat for s, _ in valid_pairs]
    yv_true = [y for _, y in valid_pairs]

    if len(valid_pairs) >= 2 and len(set(yv_true)) > 1 and len(set(yv_pred)) > 1:
        qwk = float(cohen_kappa_score(yv_true, yv_pred, weights="quadratic"))
        kappa = float(cohen_kappa_score(yv_true, yv_pred))
    else:
        qwk = None
        kappa = None

    exact_acc = float(np.mean([p == t for p, t in zip(yv_pred, yv_true)])) if valid_pairs else 0.0
    within_1_acc = float(np.mean([abs(p - t) <= 1 for p, t in zip(yv_pred, yv_true)])) if valid_pairs else 0.0
    mae = float(np.mean([abs(p - t) for p, t in zip(yv_pred, yv_true)])) if valid_pairs else 0.0

    ece = None
    if correctness_model is not None and valid_pairs:
        X_sig = np.asarray([[s.sigma] for s, _ in valid_pairs], dtype=float)
        probs = correctness_model.predict_proba(X_sig)[:, 1]
        correct = [int(p == t) for p, t in zip(yv_pred, yv_true)]
        ece = expected_calibration_error(probs, correct, n_bins=ece_bins)

    costs = summarize_costs_and_support(graded, tau=tau)

    return {
        "n": n,
        "alpha": alpha,
        "target_coverage": round(target_cov, 4),
        "empirical_coverage": round(emp_cov, 4),
        "coverage_gap": round(target_cov - emp_cov, 4),
        "coverage_flagged": bool(flagged),
        "n_released": n_rel,
        "release_rate": round(release_rate, 4),
        "escalation_rate": round(escalation_rate, 4),
        "released_exact_error": None if rel_exact_err is None else round(rel_exact_err, 4),
        "released_mae": None if rel_mae is None else round(rel_mae, 4),
        "released_within_1_acc": None if rel_within_1 is None else round(rel_within_1, 4),
        "avg_set_size": round(float(np.mean([len(s.prediction_set or []) for s in graded])), 4) if n else 0.0,
        "qwk": None if qwk is None else round(qwk, 4),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "exact_accuracy": round(exact_acc, 4),
        "within_1_accuracy": round(within_1_acc, 4),
        "mae": round(mae, 4),
        "ece": None if ece is None else round(ece, 4),
        "iter_rate": costs["iterative_route_rate"],
        "mean_llm_calls": costs["mean_llm_calls"],
        "mean_tokens": costs["mean_tokens"],
        "mean_latency_s": costs["mean_latency_s"],
        "claim_support_rate": costs["claim_support_rate"],
        "mean_support_per_answer": costs["mean_support_per_answer"],
    }


def recompute_calibration(
    router: LearnedRouter,
    dev_pair: tuple[Sequence[State], Sequence[State]],
    dev_labels: Mapping[str, int],
    sp_by_id: Mapping[str, State],
    it_by_id: Mapping[str, State],
    cal_ids: Sequence[str],
    cal_labels: Mapping[str, int],
    alpha: float,
    cfg: dict,
    forbidden_cal_ids: set[str],
):
    """Route dev and cal_ids with the given router, refit w1..w3 on dev, and recompute q_hat.

    Strictly forbids any escalated-only or unseen-test IDs from reaching calibration or dev fitting.
    """
    base = float(cfg["conformal"]["sigma_base"])
    seed = int(cfg["seed"])

    routed_dev, _ = route_split_states(dev_pair[0], dev_pair[1], router.predict_mode)
    weights = fit_uncertainty_weights(routed_dev, dev_labels, base=base, forbidden_ids=forbidden_cal_ids)
    clf = fit_correctness_model(
        routed_dev, dev_labels, weights, base=base, seed=seed, forbidden_ids=forbidden_cal_ids
    )

    cal_sp = [sp_by_id[sid] for sid in cal_ids]
    cal_it = [it_by_id[sid] for sid in cal_ids]
    routed_cal, cal_iter_rate = route_split_states(cal_sp, cal_it, router.predict_mode)

    scores = nonconformity_scores(
        routed_cal, cal_labels, weights, base=base, forbidden_ids=forbidden_cal_ids
    )
    q_hat = conformal_quantile(scores, alpha)
    q_crepes = cross_check_crepes(
        routed_cal, cal_labels, weights, alpha, base=base, forbidden_ids=forbidden_cal_ids
    )
    crepes_diff = 0.0 if (math.isinf(q_hat) and math.isinf(q_crepes)) else abs(q_hat - q_crepes)
    return weights, clf, q_hat, cal_iter_rate, crepes_diff


def simulate_feedback_loop(
    rt_pair: tuple[Sequence[State], Sequence[State]],
    rt_labels: Mapping[str, int],
    dev_pair: tuple[Sequence[State], Sequence[State]],
    dev_labels: Mapping[str, int],
    cal_pair: tuple[Sequence[State], Sequence[State]],
    cal_labels: Mapping[str, int],
    test_pair: tuple[Sequence[State], Sequence[State]],
    test_labels: Mapping[str, int],
    cfg: dict,
    alpha: float | None = None,
    initial_calibration_n: int | None = None,
    n_rounds: int | None = None,
    retrain_every_round: bool | None = None,
    checkpoint_dir: Path | None = None,
    initial_router: LearnedRouter | None = None,
) -> dict:
    """Run the multi-round bias-free feedback loop simulation on cached (single-pass, iterative) pairs."""
    seed = int(cfg["seed"])
    alpha_val = float(cfg["alpha"] if alpha is None else alpha)
    audit_fraction = float(cfg["audit_fraction"])
    gamma = float(cfg["gamma"])
    lambda_cost = float(cfg["lambda_cost"])
    tau = float(cfg["tau"])
    base = float(cfg["conformal"]["sigma_base"])
    ece_bins = int(cfg["conformal"]["ece_bins"])
    flag_margin = float(cfg["conformal"]["coverage_flag_margin"])

    fcfg = cfg.get("feedback", {})
    init_cal_n = int(fcfg.get("initial_calibration_n", 50) if initial_calibration_n is None else initial_calibration_n)
    rounds_n = int(fcfg.get("n_rounds", 5) if n_rounds is None else n_rounds)
    do_retrain = bool(fcfg.get("retrain_every_round", True) if retrain_every_round is None else retrain_every_round)

    # Index all cached single-pass and iterative states by answer ID (zero new LLM calls).
    sp_by_id: dict[str, State] = {}
    it_by_id: dict[str, State] = {}
    for pair in (rt_pair, dev_pair, cal_pair, test_pair):
        for s in pair[0]:
            sp_by_id[s.id] = s
        for s in pair[1]:
            it_by_id[s.id] = s

    # Sample the initial calibration subset deterministically.
    all_cal_ids = sorted(s.id for s in cal_pair[0])
    actual_init_cal = min(init_cal_n, len(all_cal_ids))
    init_cal_ids = sorted(random.Random(seed).sample(all_cal_ids, actual_init_cal))

    rt_ids = sorted(s.id for s in rt_pair[0])
    all_test_ids = sorted(s.id for s in test_pair[0])
    rounds = partition_into_rounds(all_test_ids, rounds_n, seed=seed)

    store = FeedbackStore(
        initial_cal_ids=init_cal_ids,
        initial_cal_labels=cal_labels,
        initial_rt_ids=rt_ids,
        initial_rt_labels=rt_labels,
    )

    # Initial router (frozen Phase 6 model if provided, else trained strictly on router_train).
    if initial_router is not None:
        router = initial_router
    else:
        forbidden_init = set(dev_labels) | set(cal_labels) | set(test_labels)
        router = train_router(
            rt_pair[0], rt_pair[1], rt_labels,
            gamma=gamma, lambda_cost=lambda_cost, seed=seed, forbidden_ids=forbidden_init,
        )

    # Initial calibration before Round 1 (strictly isolated from all test IDs).
    weights, clf, q_hat, init_cal_iter_rate, init_crepes_diff = recompute_calibration(
        router=router,
        dev_pair=dev_pair,
        dev_labels=dev_labels,
        sp_by_id=sp_by_id,
        it_by_id=it_by_id,
        cal_ids=store.cal_ids,
        cal_labels=store.cal_labels,
        alpha=alpha_val,
        cfg=cfg,
        forbidden_cal_ids=set(all_test_ids),
    )

    initial_state = {
        "initial_calibration_n": actual_init_cal,
        "initial_router_train_n": len(store.router_train_ids),
        "initial_q_hat": None if math.isinf(q_hat) else round(q_hat, 6),
        "initial_cal_iter_rate": round(init_cal_iter_rate, 4),
        "initial_crepes_abs_diff": round(init_crepes_diff, 12),
        "initial_weights": {
            "w1_std_marks": round(weights[0], 6),
            "w2_one_minus_support": round(weights[1], 6),
            "w3_one_minus_c_R": round(weights[2], 6),
        },
    }

    # Independent RNG stream for random audit draws.
    audit_rng = random.Random(seed + 1009)
    graded_cumulative: list[State] = []
    revealed_test_labels: dict[str, int] = {}
    round_records = []

    for r_idx, round_ids in enumerate(rounds, 1):
        future_ids = {sid for later in rounds[r_idx:] for sid in later}

        # Step A: Grade round BEFORE revealing any labels from this round.
        q_hat_before = q_hat
        cal_size_before = len(store.cal_ids)
        rt_size_before = len(store.router_train_ids)

        round_sp = [sp_by_id[sid] for sid in round_ids]
        round_it = [it_by_id[sid] for sid in round_ids]
        routed_round, _ = route_split_states(round_sp, round_it, router.predict_mode)
        graded_round = [grade_state(s, weights, q_hat_before, base=base) for s in routed_round]

        # Step B: Draw random audit sample independently of release decision.
        audit_ids = draw_audit_ids(round_ids, audit_fraction, audit_rng)

        # Step C: Reveal labels ONLY for round r_idx to evaluate and supply feedback.
        round_labels = {sid: int(test_labels[sid]) for sid in round_ids}
        round_metrics = _metrics_from_graded(
            graded_round, round_labels, alpha=alpha_val, tau=tau,
            correctness_model=clf, ece_bins=ece_bins, flag_margin=flag_margin,
        )

        graded_cumulative.extend(graded_round)
        revealed_test_labels.update(round_labels)
        cum_metrics = _metrics_from_graded(
            graded_cumulative, revealed_test_labels, alpha=alpha_val, tau=tau,
            correctness_model=clf, ece_bins=ece_bins, flag_margin=flag_margin,
        )

        escalated_ids = {s.id for s in graded_round if s.decision == "escalate"}
        released_ids = {s.id for s in graded_round if s.decision == "release"}

        # Step D: Update feedback pools without selection bias.
        escalated_only_ids = store.add_round_feedback(audit_ids, escalated_ids, round_labels)

        # Step E: Retrain router (if enabled) and recompute q_hat from new router outputs.
        router_retrained = False
        q_hat_recomputed = False
        crepes_diff = 0.0

        if do_retrain and (audit_ids or escalated_ids):
            router = train_router(
                [sp_by_id[sid] for sid in store.router_train_ids],
                [it_by_id[sid] for sid in store.router_train_ids],
                store.router_train_labels,
                gamma=gamma,
                lambda_cost=lambda_cost,
                seed=seed,
                forbidden_ids=future_ids,
            )
            router_retrained = True

        if router_retrained or bool(audit_ids):
            forbidden_cal = store.escalated_only_ids | future_ids
            weights, clf, q_hat, _, crepes_diff = recompute_calibration(
                router=router,
                dev_pair=dev_pair,
                dev_labels=dev_labels,
                sp_by_id=sp_by_id,
                it_by_id=it_by_id,
                cal_ids=store.cal_ids,
                cal_labels=store.cal_labels,
                alpha=alpha_val,
                cfg=cfg,
                forbidden_cal_ids=forbidden_cal,
            )
            q_hat_recomputed = True

        record = {
            "round": r_idx,
            "n_round": len(round_ids),
            "cal_size_before": cal_size_before,
            "cal_size_after": len(store.cal_ids),
            "router_train_size_before": rt_size_before,
            "router_train_size_after": len(store.router_train_ids),
            "n_audit": len(audit_ids),
            "n_audit_from_released": len(audit_ids & released_ids),
            "n_audit_from_escalated": len(audit_ids & escalated_ids),
            "n_escalated": len(escalated_ids),
            "n_escalated_only": len(escalated_only_ids),
            "router_retrained": router_retrained,
            "q_hat_recomputed": q_hat_recomputed,
            "q_hat_before": None if math.isinf(q_hat_before) else round(q_hat_before, 6),
            "q_hat_after": None if math.isinf(q_hat) else round(q_hat, 6),
            "crepes_abs_diff": round(crepes_diff, 12),
            "round_metrics": round_metrics,
            "cumulative_metrics": cum_metrics,
        }
        round_records.append(record)

        # Step F: Save round checkpoint (ignored by git).
        if checkpoint_dir is not None:
            ckpt = {
                **record,
                "round_ids": list(round_ids),
                "audit_ids": sorted(audit_ids),
                "escalated_ids": sorted(escalated_ids),
                "escalated_only_ids": sorted(escalated_only_ids),
                "cal_ids_after": list(store.cal_ids),
                "router_train_ids_after": list(store.router_train_ids),
            }
            write_atomic(checkpoint_dir / f"round_{r_idx}.json", json.dumps(ckpt, indent=1))

    # Final safety invariant checks across all rounds.
    no_escalated_only_in_cal = len((set(store.cal_ids) | set(store.cal_labels)) & store.escalated_only_ids) == 0
    every_retrain_recomputed_q = all((not r["router_retrained"]) or r["q_hat_recomputed"] for r in round_records)

    esc_first = round_records[0]["round_metrics"]["escalation_rate"] if round_records else 0.0
    esc_last = round_records[-1]["round_metrics"]["escalation_rate"] if round_records else 0.0
    if esc_last < esc_first - 1e-9:
        trend = "decreased"
    elif esc_last > esc_first + 1e-9:
        trend = "increased"
    else:
        trend = "unchanged"

    return {
        "seed": seed,
        "alpha": alpha_val,
        "audit_fraction": audit_fraction,
        "retrain_every_round": do_retrain,
        "n_rounds": len(round_records),
        "n_test_total": len(all_test_ids),
        "initial_state": initial_state,
        "rounds": round_records,
        "overall_cumulative": round_records[-1]["cumulative_metrics"] if round_records else {},
        "escalation_trend": {
            "round_1_escalation_rate": esc_first,
            "final_round_escalation_rate": esc_last,
            "delta": round(esc_last - esc_first, 4),
            "direction": trend,
        },
        "invariants": {
            "no_escalated_only_label_reached_q_hat": no_escalated_only_in_cal,
            "every_router_retrain_recomputed_q_hat": every_retrain_recomputed_q,
            "final_cal_size": len(store.cal_ids),
            "final_router_train_size": len(store.router_train_ids),
            "total_escalated_only_excluded_from_cal": len(store.escalated_only_ids),
        },
    }


def run_simulate(
    alpha: float | None = None,
    initial_cal: int | None = None,
    n_rounds: int | None = None,
    retrain: bool = True,
) -> dict:
    """Run the Phase 7 simulation from cached Phase 6 verified states and save reports."""
    cfg = load_config()
    set_seed(cfg["seed"])

    rt_pair = _load_split_pair("router_train")
    dev_pair = _load_split_pair("dev")
    cal_pair = _load_split_pair("calibration")
    test_pair = _load_split_pair("test")

    rt_labels = load_split_labels("router_train", [s.id for s in rt_pair[0]])
    dev_labels = load_split_labels("dev", [s.id for s in dev_pair[0]])
    cal_labels = load_split_labels("calibration", [s.id for s in cal_pair[0]])
    test_labels = load_split_labels("test", [s.id for s in test_pair[0]])

    model_path = ROOT / cfg["router"]["model_path"]
    initial_router = load_router(model_path) if model_path.exists() else None
    ckpt_dir = ROOT / cfg["feedback"]["checkpoint_dir"]

    report = simulate_feedback_loop(
        rt_pair=rt_pair,
        rt_labels=rt_labels,
        dev_pair=dev_pair,
        dev_labels=dev_labels,
        cal_pair=cal_pair,
        cal_labels=cal_labels,
        test_pair=test_pair,
        test_labels=test_labels,
        cfg=cfg,
        alpha=alpha,
        initial_calibration_n=initial_cal,
        n_rounds=n_rounds,
        retrain_every_round=retrain,
        checkpoint_dir=ckpt_dir,
        initial_router=initial_router,
    )

    write_atomic(ROOT / "reports" / "phase7_feedback.json", json.dumps(report, indent=1))

    rows = []
    for r in report["rounds"]:
        rm = r["round_metrics"]
        cm = r["cumulative_metrics"]
        rows.append(
            {
                "round": r["round"],
                "n_round": r["n_round"],
                "cal_size_before": r["cal_size_before"],
                "cal_size_after": r["cal_size_after"],
                "router_train_size_before": r["router_train_size_before"],
                "router_train_size_after": r["router_train_size_after"],
                "n_audit": r["n_audit"],
                "n_escalated": r["n_escalated"],
                "n_escalated_only": r["n_escalated_only"],
                "router_retrained": r["router_retrained"],
                "q_hat_recomputed": r["q_hat_recomputed"],
                "q_hat_before": r["q_hat_before"],
                "q_hat_after": r["q_hat_after"],
                "iter_rate": rm["iter_rate"],
                "mean_llm_calls": rm["mean_llm_calls"],
                "empirical_coverage": rm["empirical_coverage"],
                "target_coverage": rm["target_coverage"],
                "coverage_flagged": rm["coverage_flagged"],
                "release_rate": rm["release_rate"],
                "escalation_rate": rm["escalation_rate"],
                "n_released": rm["n_released"],
                "released_exact_error": rm["released_exact_error"],
                "released_mae": rm["released_mae"],
                "avg_set_size": rm["avg_set_size"],
                "qwk": rm["qwk"],
                "mae": rm["mae"],
                "ece": rm["ece"],
                "cum_coverage": cm["empirical_coverage"],
                "cum_escalation_rate": cm["escalation_rate"],
            }
        )

    csv_path = ROOT / "reports" / "phase7_rounds.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"=== Phase 7 Feedback Loop Simulation (alpha={report['alpha']}, rounds={report['n_rounds']}) ===")
    header = (
        f"{'Rnd':>3s} {'n':>3s} {'Cal':>7s} {'RT':>7s} {'Aud':>3s} {'EscO':>4s} "
        f"{'q_bef':>6s} {'q_aft':>6s} {'Cov':>6s} {'Esc%':>6s} {'Rel':>3s} {'Iter%':>6s} {'CumCov':>6s}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        qb = "inf" if row["q_hat_before"] is None else f"{row['q_hat_before']:.3f}"
        qa = "inf" if row["q_hat_after"] is None else f"{row['q_hat_after']:.3f}"
        print(
            f"{row['round']:3d} {row['n_round']:3d} "
            f"{row['cal_size_before']:3d}->{row['cal_size_after']:<3d} "
            f"{row['router_train_size_before']:3d}->{row['router_train_size_after']:<3d} "
            f"{row['n_audit']:3d} {row['n_escalated_only']:4d} "
            f"{qb:>6s} {qa:>6s} {row['empirical_coverage']:6.3f} "
            f"{100*row['escalation_rate']:5.1f}% {row['n_released']:3d} "
            f"{100*row['iter_rate']:5.1f}% {row['cum_coverage']:6.3f}"
        )
    print()
    print("Invariants:", json.dumps(report["invariants"]))
    print("Escalation trend:", json.dumps(report["escalation_trend"]))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["simulate"])
    ap.add_argument("--alpha", type=float, default=None, help="Fixed miscoverage alpha (default from params.yaml)")
    ap.add_argument("--initial-cal", type=int, default=None, help="Initial calibration subset size")
    ap.add_argument("--rounds", type=int, default=None, help="Number of test rounds")
    ap.add_argument("--no-retrain", action="store_true", help="Disable router retraining (audit-only q_hat updates)")
    args = ap.parse_args()

    if args.command == "simulate":
        run_simulate(
            alpha=args.alpha,
            initial_cal=args.initial_cal,
            n_rounds=args.rounds,
            retrain=not args.no_retrain,
        )


if __name__ == "__main__":
    main()
