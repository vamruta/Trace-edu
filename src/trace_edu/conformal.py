"""Phase 5: conformal grading, uncertainty weighting, release rule, and evaluation.

  python -m trace_edu.conformal run-data   run single-pass pipeline on dev, calibration, test
  python -m trace_edu.conformal evaluate   fit w1..w3 on dev, calibrate on cal, evaluate test
  python -m trace_edu.conformal all        run-data followed by evaluate
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
import json
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score

from trace_edu.config import ROOT, load_config, set_seed
from trace_edu.llm import write_atomic
from trace_edu.state import State


def y_hat_of(state: State) -> int | None:
    if state.error or not state.samples:
        return None
    return int(statistics.median(s.mark for s in state.samples))


def mark_std(state: State) -> float:
    """Population std (ddof=0) of the sampled marks."""
    if not state.samples:
        return 0.0
    return float(np.std([s.mark for s in state.samples], ddof=0))


def retrieval_confidence(state: State) -> float:
    """c_R: mean sigmoid reranker score of kept passages (0.0 if none passed theta)."""
    if not state.evidence:
        return 0.0
    return float(np.mean([p.score for p in state.evidence]))


def claim_support(state: State) -> float:
    """Mean support probability of verifiable claims (0.0 if none)."""
    vals = [c.support for c in state.claims if c.verifiable and c.support is not None]
    return float(np.mean(vals)) if vals else 0.0


def uncertainty_features(state: State) -> tuple[float, float, float]:
    """Return (std(marks), 1 - support, 1 - c_R)."""
    return (mark_std(state), 1.0 - claim_support(state), 1.0 - retrieval_confidence(state))


def compute_sigma(state: State, weights: Sequence[float], base: float = 0.25) -> float:
    """sigma = base + w1*std(marks) + w2*(1 - support) + w3*(1 - c_R)."""
    f1, f2, f3 = uncertainty_features(state)
    w1, w2, w3 = weights
    return float(base + w1 * f1 + w2 * f2 + w3 * f3)


def _check_no_forbidden(ids: set[str], label_ids: set[str], forbidden_ids: set[str] | None, role: str) -> None:
    if not forbidden_ids:
        return
    leaked = (ids | label_ids) & set(forbidden_ids)
    if leaked:
        raise PermissionError(
            f"{role} attempted to access {len(leaked)} forbidden/test ID(s), e.g. {sorted(leaked)[:3]}"
        )


def fit_uncertainty_weights(
    dev_states: Sequence[State],
    dev_labels: Mapping[str, int],
    base: float = 0.25,
    zero_indices: Sequence[int] = (),
    forbidden_ids: set[str] | None = None,
) -> tuple[float, float, float]:
    """Fit non-negative weights w1, w2, w3 on dev to predict |y_hat - y|.

    zero_indices can fix selected weights to 0 (e.g. (1,) for w2=0 ablation without verifier).
    """
    _check_no_forbidden({s.id for s in dev_states}, set(dev_labels), forbidden_ids, "fit_uncertainty_weights")
    rows, targets = [], []
    for s in dev_states:
        yh = y_hat_of(s)
        if yh is None:
            continue
        if s.id not in dev_labels:
            raise KeyError(f"Missing dev label for {s.id}")
        rows.append(uncertainty_features(s))
        targets.append(abs(yh - dev_labels[s.id]) - base)
    if not rows:
        return (0.0, 0.0, 0.0)
    X = np.asarray(rows, dtype=float)
    y = np.asarray(targets, dtype=float)
    keep = [i for i in range(3) if i not in set(zero_indices)]
    if not keep:
        return (0.0, 0.0, 0.0)
    w_sub, _ = nnls(X[:, keep], y)
    w = [0.0, 0.0, 0.0]
    for idx, val in zip(keep, w_sub):
        w[idx] = float(val)
    return (w[0], w[1], w[2])


class _ConstantProbModel:
    """Fallback when all dev examples have identical correctness."""

    def __init__(self, p: float):
        self.p = float(p)
        self.coef_ = np.array([[0.0]])
        self.intercept_ = np.array([math.log(max(min(self.p, 1 - 1e-9), 1e-9) / max(min(1 - self.p, 1 - 1e-9), 1e-9))])

    def predict_proba(self, X):
        p = np.full(len(X), self.p, dtype=float)
        return np.column_stack([1.0 - p, p])


def fit_correctness_model(
    dev_states: Sequence[State],
    dev_labels: Mapping[str, int],
    weights: Sequence[float],
    base: float = 0.25,
    seed: int = 42,
    forbidden_ids: set[str] | None = None,
):
    """Fit logistic regression for P(mark correct | sigma) on dev for ECE."""
    _check_no_forbidden({s.id for s in dev_states}, set(dev_labels), forbidden_ids, "fit_correctness_model")
    sigmas, correct = [], []
    for s in dev_states:
        yh = y_hat_of(s)
        if yh is None:
            continue
        if s.id not in dev_labels:
            raise KeyError(f"Missing dev label for {s.id}")
        sigmas.append([compute_sigma(s, weights, base)])
        correct.append(int(yh == dev_labels[s.id]))
    if not sigmas:
        return _ConstantProbModel(0.5)
    if len(set(correct)) < 2:
        return _ConstantProbModel(float(np.mean(correct)))
    clf = LogisticRegression(random_state=seed)
    clf.fit(np.asarray(sigmas, dtype=float), np.asarray(correct, dtype=int))
    return clf


def expected_calibration_error(probs: Sequence[float], correct: Sequence[int], n_bins: int = 10) -> float:
    """Standard equal-width Expected Calibration Error on [0, 1]."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(correct, dtype=float)
    if len(p) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def nonconformity_score(y_hat: int, y_true: int, sigma: float) -> float:
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}")
    return abs(y_hat - y_true) / float(sigma)


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Return the ceil((n + 1) * (1 - alpha))-th smallest calibration score.

    Uses Decimal arithmetic for the rank index to avoid IEEE-754 boundary rounding errors.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(scores)
    if n == 0:
        return math.inf
    ordered = sorted(float(s) for s in scores)
    k = math.ceil(Decimal(n + 1) * (Decimal(1) - Decimal(str(alpha))))
    if k > n:
        return math.inf
    if k <= 0:
        return 0.0
    return ordered[k - 1]


def nonconformity_scores(
    cal_states: Sequence[State],
    cal_labels: Mapping[str, int],
    weights: Sequence[float],
    base: float = 0.25,
    forbidden_ids: set[str] | None = None,
) -> list[float]:
    """Compute calibration nonconformity scores strictly isolated from forbidden/test IDs."""
    _check_no_forbidden({s.id for s in cal_states}, set(cal_labels), forbidden_ids, "calibrate")
    scores = []
    for s in cal_states:
        if s.id not in cal_labels:
            raise KeyError(f"Missing calibration label for {s.id}")
        yh = y_hat_of(s)
        if yh is None:
            scores.append(math.inf)
        else:
            sig = compute_sigma(s, weights, base)
            scores.append(nonconformity_score(yh, cal_labels[s.id], sig))
    return scores


def calibrate(
    cal_states: Sequence[State],
    cal_labels: Mapping[str, int],
    weights: Sequence[float],
    alpha: float,
    base: float = 0.25,
    forbidden_ids: set[str] | None = None,
) -> tuple[float, list[float]]:
    """Compute q_hat and all calibration nonconformity scores."""
    scores = nonconformity_scores(cal_states, cal_labels, weights, base=base, forbidden_ids=forbidden_ids)
    return conformal_quantile(scores, alpha), scores


def cross_check_crepes(
    cal_states: Sequence[State],
    cal_labels: Mapping[str, int],
    weights: Sequence[float],
    alpha: float,
    base: float = 0.25,
    forbidden_ids: set[str] | None = None,
) -> float:
    """Compute q_hat using crepes.ConformalRegressor for cross-checking."""
    from crepes import ConformalRegressor

    _check_no_forbidden({s.id for s in cal_states}, set(cal_labels), forbidden_ids, "cross_check_crepes")
    residuals, sigmas = [], []
    for s in cal_states:
        if s.id not in cal_labels:
            raise KeyError(f"Missing calibration label for {s.id}")
        yh = y_hat_of(s)
        if yh is None:
            residuals.append(math.inf)
            sigmas.append(1.0)
        else:
            residuals.append(float(cal_labels[s.id] - yh))
            sigmas.append(compute_sigma(s, weights, base))
    cr = ConformalRegressor().fit(residuals=np.asarray(residuals), sigmas=np.asarray(sigmas))
    # Subtract 1e-12 from confidence so crepes's int((1 - confidence)*(n+1)) does not
    # lose 1 due to IEEE-754 float error (e.g. 1 - 0.8 = 0.19999999999999996 when (n+1)*alpha is integer).
    lo, hi = cr.predict_int(
        y_hat=np.array([0.0]), sigmas=np.array([1.0]), confidence=max(0.0, (1.0 - alpha) - 1e-12)
    )[0]
    if math.isinf(hi) or math.isinf(lo):
        return math.inf
    return float((hi - lo) / 2.0)


def predict_set(
    y_hat: int,
    sigma: float,
    q_hat: float,
    max_mark: int = 5,
) -> tuple[tuple[float, float], list[int]]:
    """Return continuous interval [y_hat - q_hat*sigma, y_hat + q_hat*sigma] and integer prediction set."""
    if math.isinf(q_hat):
        return (0.0, float(max_mark)), list(range(0, max_mark + 1))
    lo = float(y_hat - q_hat * sigma)
    hi = float(y_hat + q_hat * sigma)
    pset = [m for m in range(0, max_mark + 1) if lo - 1e-12 <= m <= hi + 1e-12]
    return (round(lo, 6), round(hi, 6)), pset


def grade_fields(
    state: State,
    weights: Sequence[float],
    q_hat: float,
    base: float = 0.25,
    require_evidence: bool = True,
) -> dict:
    """Compute the Grader agent's owned fields for a single state.

    require_evidence=True (default for all RAG modes) auto-escalates when no passage
    passed theta. Set require_evidence=False only for the Zero-shot (no RAG) baseline.
    """
    yh = y_hat_of(state)
    sig = compute_sigma(state, weights, base)
    if state.error or yh is None:
        return {
            "y_hat": None,
            "sigma": round(sig, 6),
            "interval": None,
            "prediction_set": [],
            "decision": "escalate",
        }
    interval, pset = predict_set(yh, sig, q_hat, state.max_mark)
    # Release only when evidence exists (in RAG modes) AND prediction set holds exactly one mark.
    if require_evidence and not state.evidence:
        decision = "escalate"
    elif len(pset) == 1:
        decision = "release"
    else:
        decision = "escalate"
    return {
        "y_hat": yh,
        "sigma": round(sig, 6),
        "interval": interval,
        "prediction_set": pset,
        "decision": decision,
    }


def grade_state(
    state: State,
    weights: Sequence[float],
    q_hat: float,
    base: float = 0.25,
    require_evidence: bool = True,
) -> State:
    return state.model_copy(
        update=grade_fields(state, weights, q_hat, base=base, require_evidence=require_evidence)
    )


def evaluate_predictions(
    test_states: Sequence[State],
    test_labels: Mapping[str, int],
    alpha: float,
    weights: Sequence[float],
    q_hat: float,
    correctness_model=None,
    base: float = 0.25,
    ece_bins: int = 10,
    flag_margin: float = 0.03,
    require_evidence: bool = True,
) -> dict:
    """Grade test states and compute coverage, release, released-error, and accuracy metrics."""
    graded = [
        grade_state(s, weights, q_hat, base=base, require_evidence=require_evidence)
        for s in test_states
    ]
    n = len(graded)
    y_true = [test_labels[s.id] for s in graded]

    covered = [y in (s.prediction_set or []) for s, y in zip(graded, y_true)]
    emp_cov = float(np.mean(covered)) if n else 0.0
    target_cov = 1.0 - alpha
    flagged = emp_cov < (target_cov - flag_margin)

    released_pairs = [(s.y_hat, y) for s, y in zip(graded, y_true) if s.decision == "release" and s.y_hat is not None]
    n_rel = len(released_pairs)
    release_rate = n_rel / n if n else 0.0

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

    return {
        "alpha": alpha,
        "target_coverage": round(target_cov, 4),
        "n": n,
        "q_hat": None if math.isinf(q_hat) else round(q_hat, 6),
        "q_hat_inf": math.isinf(q_hat),
        "empirical_coverage": round(emp_cov, 4),
        "coverage_gap": round(target_cov - emp_cov, 4),
        "coverage_flagged": bool(flagged),
        "n_released": n_rel,
        "release_rate": round(release_rate, 4),
        "abstention_rate": round(1.0 - release_rate, 4),
        "no_evidence_count": sum(not s.evidence for s in graded),
        "avg_set_size": round(float(np.mean([len(s.prediction_set or []) for s in graded])), 4) if n else 0.0,
        "released_exact_error": None if rel_exact_err is None else round(rel_exact_err, 4),
        "released_mae": None if rel_mae is None else round(rel_mae, 4),
        "released_within_1_acc": None if rel_within_1 is None else round(rel_within_1, 4),
        "qwk": None if qwk is None else round(qwk, 4),
        "cohen_kappa": None if kappa is None else round(kappa, 4),
        "exact_accuracy": round(exact_acc, 4),
        "within_1_accuracy": round(within_1_acc, 4),
        "mae": round(mae, 4),
        "ece": None if ece is None else round(ece, 4),
    }


def load_verified_split(split: str, mode: str = "single-pass") -> list[State]:
    path = ROOT / "cache" / "verified" / f"{split}_{mode}.json"
    if not path.exists():
        sys.exit(f"Missing {path}. Run: python -m trace_edu.conformal run-data")
    return [State.model_validate(x) for x in json.loads(path.read_text(encoding="utf-8"))]


def load_split_labels(split: str, ids: Sequence[str] | None = None) -> dict[str, int]:
    """Load ground-truth integer marks ONLY for IDs belonging to the named split."""
    splits_path = ROOT / "data" / "splits" / "mohler.json"
    data_path = ROOT / "data" / "processed" / "mohler.jsonl"
    manifest = json.loads(splits_path.read_text(encoding="utf-8"))
    allowed = set(manifest[split])
    if ids is not None:
        outside = set(ids) - allowed
        if outside:
            raise PermissionError(f"Requested IDs outside split '{split}': {sorted(outside)[:3]}")
        allowed = set(ids)
    labels = {}
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in allowed:
                labels[r["id"]] = int(r["mark"])
    return labels


def run_data(splits: Sequence[str] = ("dev", "calibration", "test"), mode: str = "single-pass") -> None:
    """Run generation + verification on each requested split, reusing one loaded index."""
    from trace_edu.kb import load_index
    from trace_edu.verify import run_split

    index = load_index()
    for sp in splits:
        print(f"=== Running {sp} ({mode}) ===")
        run_split(sp, mode=mode, index=index)


def run_evaluate(mode: str = "single-pass") -> dict:
    """Fit uncertainty & logistic models on dev, calibrate on calibration, evaluate on test."""
    cfg = load_config()
    set_seed(cfg["seed"])
    ccfg = cfg["conformal"]
    base = float(ccfg["sigma_base"])
    ece_bins = int(ccfg["ece_bins"])
    flag_margin = float(ccfg["coverage_flag_margin"])

    dev_states = load_verified_split("dev", mode)
    cal_states = load_verified_split("calibration", mode)
    test_states = load_verified_split("test", mode)

    test_ids = {s.id for s in test_states}
    manifest = json.loads((ROOT / "data" / "splits" / "mohler.json").read_text(encoding="utf-8"))
    all_test_ids = set(manifest["test"])

    # Strictly isolated label dicts: dev and calibration never receive test IDs.
    dev_labels = load_split_labels("dev", [s.id for s in dev_states])
    cal_labels = load_split_labels("calibration", [s.id for s in cal_states])

    weights = fit_uncertainty_weights(dev_states, dev_labels, base=base, forbidden_ids=all_test_ids)
    clf = fit_correctness_model(
        dev_states, dev_labels, weights, base=base, seed=cfg["seed"], forbidden_ids=all_test_ids
    )

    # Save intermediate nonconformity scores in cache/ (ignored by git).
    cal_scores = nonconformity_scores(cal_states, cal_labels, weights, base=base, forbidden_ids=all_test_ids)
    inter_path = ROOT / "cache" / "conformal" / f"cal_scores_{mode}.json"
    write_atomic(
        inter_path,
        json.dumps(
            {
                "mode": mode,
                "weights": {"w1_std": weights[0], "w2_support": weights[1], "w3_retrieval": weights[2]},
                "base": base,
                "scores": {s.id: (None if math.isinf(sc) else sc) for s, sc in zip(cal_states, cal_scores)},
            },
            indent=1,
        ),
    )

    # Cross-check q_hat with crepes on calibration split.
    crepes_checks = {}
    q_hats = {}
    for alpha in ccfg["alphas"]:
        qh = conformal_quantile(cal_scores, alpha)
        q_crepes = cross_check_crepes(cal_states, cal_labels, weights, alpha, base=base, forbidden_ids=all_test_ids)
        diff = 0.0 if (math.isinf(qh) and math.isinf(q_crepes)) else abs(qh - q_crepes)
        q_hats[alpha] = qh
        crepes_checks[str(alpha)] = {
            "own_q_hat": None if math.isinf(qh) else round(qh, 6),
            "crepes_q_hat": None if math.isinf(q_crepes) else round(q_crepes, 6),
            "abs_diff": round(diff, 12),
        }

    # Only now load test labels for evaluation (never touched during fitting or calibration).
    test_labels = load_split_labels("test", sorted(test_ids))
    dev_eval = evaluate_predictions(
        dev_states, dev_labels, cfg["alpha"], weights, q_hats[cfg["alpha"]],
        correctness_model=clf, base=base, ece_bins=ece_bins, flag_margin=flag_margin,
    )

    test_by_alpha = {}
    summary_rows = []
    for alpha in ccfg["alphas"]:
        res = evaluate_predictions(
            test_states, test_labels, alpha, weights, q_hats[alpha],
            correctness_model=clf, base=base, ece_bins=ece_bins, flag_margin=flag_margin,
        )
        test_by_alpha[str(alpha)] = res
        summary_rows.append(res)

    curve_rows = []
    for alpha in ccfg["curve_alphas"]:
        qh = conformal_quantile(cal_scores, alpha)
        res = evaluate_predictions(
            test_states, test_labels, alpha, weights, qh,
            correctness_model=clf, base=base, ece_bins=ece_bins, flag_margin=flag_margin,
        )
        curve_rows.append(
            {
                "alpha": alpha,
                "target_coverage": res["target_coverage"],
                "q_hat": res["q_hat"],
                "empirical_coverage": res["empirical_coverage"],
                "release_rate": res["release_rate"],
                "abstention_rate": res["abstention_rate"],
                "n_released": res["n_released"],
                "released_exact_error": res["released_exact_error"],
                "released_mae": res["released_mae"],
                "avg_set_size": res["avg_set_size"],
                "coverage_flagged": res["coverage_flagged"],
            }
        )

    report = {
        "mode": mode,
        "seed": cfg["seed"],
        "splits": {"dev": len(dev_states), "calibration": len(cal_states), "test": len(test_states)},
        "sigma_base": base,
        "weights": {
            "w1_std_marks": round(weights[0], 6),
            "w2_one_minus_support": round(weights[1], 6),
            "w3_one_minus_c_R": round(weights[2], 6),
        },
        "correctness_logistic": {
            "coef_sigma": round(float(clf.coef_[0][0]), 6),
            "intercept": round(float(clf.intercept_[0]), 6),
        },
        "crepes_cross_check": crepes_checks,
        "dev_at_default_alpha": dev_eval,
        "test_by_alpha": test_by_alpha,
        "coverage_curve": curve_rows,
    }

    write_atomic(ROOT / "reports" / "phase5_conformal.json", json.dumps(report, indent=1))

    cols = [
        "alpha", "target_coverage", "q_hat", "empirical_coverage", "coverage_flagged",
        "release_rate", "abstention_rate", "n_released", "released_exact_error",
        "released_mae", "released_within_1_acc", "avg_set_size",
        "qwk", "cohen_kappa", "exact_accuracy", "within_1_accuracy", "mae", "ece",
    ]
    res_csv = ROOT / "reports" / "phase5_results.csv"
    with open(res_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary_rows)

    curve_csv = ROOT / "reports" / "phase5_coverage_curve.csv"
    with open(curve_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        w.writeheader()
        w.writerows(curve_rows)

    print(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run-data", "evaluate", "all"])
    ap.add_argument("--mode", default="single-pass", choices=["single-pass", "iterative"])
    args = ap.parse_args()
    if args.command in ("run-data", "all"):
        run_data(mode=args.mode)
    if args.command in ("evaluate", "all"):
        run_evaluate(mode=args.mode)


if __name__ == "__main__":
    main()
