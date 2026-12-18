"""Phase 6: learned logistic-regression router, baselines, and conformal recalibration.

  python -m trace_edu.router run-data   cache both single-pass and iterative on all splits
  python -m trace_edu.router train      train and freeze the learned router on router_train
  python -m trace_edu.router evaluate   recompute q_hat on calibration and evaluate test
  python -m trace_edu.router all        run-data, train, then evaluate
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from trace_edu.config import ROOT, load_config, set_seed
from trace_edu.conformal import (
    claim_support,
    conformal_quantile,
    cross_check_crepes,
    evaluate_predictions,
    fit_correctness_model,
    fit_uncertainty_weights,
    load_split_labels,
    nonconformity_scores,
    y_hat_of,
)
from trace_edu.llm import write_atomic
from trace_edu.retrieval import tokenize
from trace_edu.state import State

Mode = Literal["single-pass", "iterative"]

META_EDU_CITATION = (
    "Sinha, S. R., Parikh, A., & Sweta, S. (2026). Meta-Edu: An adaptive multi-agent "
    "framework for educational content generation and assessment. In 2026 IEEE "
    "International Conference on AI Engineering and Innovations (AIEI), [MISSING: month], "
    "pp. [MISSING: pages], [MISSING: city]. IEEE. "
    "https://doi.org/10.1109/AIEI69164.2026.11497270"
)

KEYWORD_ROUTER_LABEL = "keyword router (Meta-Edu-style)"

# Frozen before any test-set evaluation. Do not tune on test data.
ITERATIVE_TRIGGERS_V1: tuple[str, ...] = (
    r"how",
    r"why",
    r"explain",
    r"describe",
    r"compare",
    r"contrast",
    r"difference",
    r"advantages?",
    r"disadvantages?",
    r"trade-?offs?",
    r"trace",
    r"analy[sz]e",
    r"justify",
    r"prove",
    r"steps?",
    r"complexity",
    r"big-?o",
    r"asymptotic",
    r"amortized",
    r"running time",
    r"worst-case",
    r"best-case",
    r"average-case",
)
ITERATIVE_TRIGGER_RE = re.compile(r"\b(?:" + "|".join(ITERATIVE_TRIGGERS_V1) + r")\b", re.I)

# Meta-Edu Algorithm 1 verbatim task-type substrings.
META_EDU_ALGO1_SUBSTRINGS: tuple[str, ...] = ("quiz", "mcq", "assessment", "exam")

FEATURE_NAMES: tuple[str, ...] = (
    "retrieval_score_mean",
    "retrieval_score_spread",
    "passage_agreement",
    "qtype_definition",
    "qtype_procedural",
    "qtype_comparative",
    "qtype_causal_analytical",
    "answer_length",
)

_QTYPE_DEF_RE = re.compile(r"\b(?:what is|what are|what does|define|definition)\b", re.I)
_QTYPE_PROC_RE = re.compile(r"\b(?:how|steps?|trace|implement|algorithm|work)\b", re.I)
_QTYPE_COMP_RE = re.compile(
    r"\b(?:difference|compare|contrast|versus|vs\.?|advantages?|disadvantages?|trade-?offs?)\b",
    re.I,
)
_QTYPE_ANAL_RE = re.compile(
    r"\b(?:why|explain|describe|causes?|when|complexity|running time|"
    r"worst-case|best-case|average-case|big-?o|asymptotic|amortized|prove|justify|analy[sz]e)\b",
    re.I,
)


def keyword_route(question: str, triggers: Sequence[str] | None = None) -> Mode:
    """Keyword router (Meta-Edu-style, adapted to question text).

    Routes to 'iterative' if the question matches the frozen trigger regex with word
    boundaries (case-insensitive), else 'single-pass'.
    """
    pattern = (
        ITERATIVE_TRIGGER_RE
        if triggers is None
        else re.compile(r"\b(?:" + "|".join(triggers) + r")\b", re.I)
    )
    return "iterative" if pattern.search(question or "") else "single-pass"


def meta_edu_algo1_route(
    content_type_or_text: str,
    substrings: Sequence[str] = META_EDU_ALGO1_SUBSTRINGS,
) -> Mode:
    """Meta-Edu Algorithm 1 verbatim: case-insensitive substring match against
    ('quiz', 'mcq', 'assessment', 'exam').

    Keys on task/content type, so on question-level Mohler data it is reported as a footnote.
    """
    lowered = (content_type_or_text or "").lower()
    return "iterative" if any(k in lowered for k in substrings) else "single-pass"


def state_llm_calls(state: State) -> int:
    """Total logged LLM calls for this answer."""
    return sum(1 for e in state.log if e.model is not None)


def state_tokens(state: State) -> int:
    """Total logged LLM tokens (prompt + output) for this answer."""
    return sum(int(e.tokens) for e in state.log if e.model is not None)


def state_latency(state: State) -> float:
    """Total logged LLM latency in seconds for this answer."""
    return float(sum(float(e.latency) for e in state.log if e.model is not None))


def mode_loss(state: State, y_true: int, gamma: float, lambda_cost: float) -> float:
    """Router loss: |y_hat - y| / max_mark + gamma * (1 - support) + lambda_cost * calls.

    On Mohler (max_mark=5), |y_hat - y| / max_mark is |y_hat - y| / 5.
    """
    yh = y_hat_of(state)
    err = 1.0 if yh is None else abs(yh - y_true) / float(state.max_mark)
    sup = claim_support(state)
    calls = state_llm_calls(state)
    return float(err + gamma * (1.0 - sup) + lambda_cost * calls)


def oracle_label(
    single_state: State,
    iter_state: State,
    y_true: int,
    gamma: float,
    lambda_cost: float,
) -> int:
    """Return 1 ('iterative') if iterative has strictly lower loss than single-pass, else 0."""
    loss_sp = mode_loss(single_state, y_true, gamma, lambda_cost)
    loss_it = mode_loss(iter_state, y_true, gamma, lambda_cost)
    return 1 if loss_it < loss_sp else 0


def passage_agreement(state: State) -> float:
    """Mean pairwise Jaccard token overlap across retrieved passages.

    Returns 0.0 when no passages were retrieved and 1.0 when a single passage was kept.
    """
    n = len(state.evidence)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    token_sets = [set(tokenize(p.text)) for p in state.evidence]
    overlaps = []
    for i in range(n):
        for j in range(i + 1, n):
            union = token_sets[i] | token_sets[j]
            overlaps.append(len(token_sets[i] & token_sets[j]) / len(union) if union else 0.0)
    return float(np.mean(overlaps))


def question_type_features(question: str) -> tuple[float, float, float, float]:
    """Deterministic binary indicators for question type (definition, procedural, comparative, analytical)."""
    q = question or ""
    return (
        1.0 if _QTYPE_DEF_RE.search(q) else 0.0,
        1.0 if _QTYPE_PROC_RE.search(q) else 0.0,
        1.0 if _QTYPE_COMP_RE.search(q) else 0.0,
        1.0 if _QTYPE_ANAL_RE.search(q) else 0.0,
    )


def extract_features(state: State) -> list[float]:
    """Extract the 5 router feature groups (8 numeric columns) using only pre-generation fields:
    retrieval score mean & spread, passage agreement, question type, and student answer length.
    """
    scores = [float(p.score) for p in state.evidence]
    mean_sc = float(np.mean(scores)) if scores else 0.0
    spread_sc = float(np.std(scores, ddof=0)) if len(scores) >= 2 else 0.0
    agree = passage_agreement(state)
    q_def, q_proc, q_comp, q_anal = question_type_features(state.question)
    ans_len = float(len((state.student_answer or "").split()))
    return [mean_sc, spread_sc, agree, q_def, q_proc, q_comp, q_anal, ans_len]


@dataclass
class LearnedRouter:
    """Serializable logistic-regression router (with constant-class fallback)."""

    pipeline: Pipeline | None
    constant_class: int | None
    feature_names: tuple[str, ...]
    gamma: float
    lambda_cost: float
    seed: int
    train_ids: tuple[str, ...]
    oracle_iterative_rate: float

    def predict_proba(self, states: Sequence[State]) -> np.ndarray:
        """Probability of routing each state to 'iterative'."""
        if not states:
            return np.zeros(0, dtype=float)
        if self.pipeline is None:
            val = 1.0 if self.constant_class == 1 else 0.0
            return np.full(len(states), val, dtype=float)
        X = np.asarray([extract_features(s) for s in states], dtype=float)
        return self.pipeline.predict_proba(X)[:, 1].astype(float)

    def predict_modes(self, states: Sequence[State]) -> list[Mode]:
        probs = self.predict_proba(states)
        return ["iterative" if float(p) >= 0.5 else "single-pass" for p in probs]

    def predict_mode(self, state: State) -> Mode:
        return self.predict_modes([state])[0]

    def coefficients(self) -> dict[str, float] | None:
        if self.pipeline is None:
            return None
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        out = {name: round(float(c), 6) for name, c in zip(self.feature_names, clf.coef_[0])}
        out["intercept"] = round(float(clf.intercept_[0]), 6)
        return out


def _check_not_forbidden(ids: set[str], forbidden_ids: set[str] | None, role: str) -> None:
    if not forbidden_ids:
        return
    leaked = ids & set(forbidden_ids)
    if leaked:
        raise PermissionError(
            f"{role} attempted to use {len(leaked)} forbidden ID(s), e.g. {sorted(leaked)[:3]}"
        )


def train_router(
    single_states: Sequence[State],
    iter_states: Sequence[State],
    labels: Mapping[str, int],
    gamma: float,
    lambda_cost: float,
    seed: int = 42,
    forbidden_ids: set[str] | None = None,
) -> LearnedRouter:
    """Train a logistic-regression router on paired single-pass and iterative states.

    Strictly forbids any calibration/test IDs from appearing in states or labels.
    """
    sp_by_id = {s.id: s for s in single_states}
    it_by_id = {s.id: s for s in iter_states}
    all_ids = set(sp_by_id) | set(it_by_id) | set(labels)
    _check_not_forbidden(all_ids, forbidden_ids, "train_router")

    if set(sp_by_id) != set(it_by_id):
        missing_it = sorted(set(sp_by_id) - set(it_by_id))[:3]
        missing_sp = sorted(set(it_by_id) - set(sp_by_id))[:3]
        raise ValueError(
            f"single_states and iter_states IDs do not match "
            f"(missing in iter: {missing_it}, missing in single: {missing_sp})"
        )

    ordered_ids = sorted(sp_by_id)
    if not ordered_ids:
        raise ValueError("Cannot train router on an empty training set")

    X_rows, y_rows = [], []
    for sid in ordered_ids:
        if sid not in labels:
            raise KeyError(f"Missing router-train label for {sid}")
        X_rows.append(extract_features(sp_by_id[sid]))
        y_rows.append(oracle_label(sp_by_id[sid], it_by_id[sid], labels[sid], gamma, lambda_cost))

    X = np.asarray(X_rows, dtype=float)
    y = np.asarray(y_rows, dtype=int)
    oracle_rate = float(np.mean(y))

    if len(set(y.tolist())) < 2:
        return LearnedRouter(
            pipeline=None,
            constant_class=int(y[0]),
            feature_names=FEATURE_NAMES,
            gamma=float(gamma),
            lambda_cost=float(lambda_cost),
            seed=int(seed),
            train_ids=tuple(ordered_ids),
            oracle_iterative_rate=oracle_rate,
        )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=seed, max_iter=1000)),
        ]
    )
    pipe.fit(X, y)
    return LearnedRouter(
        pipeline=pipe,
        constant_class=None,
        feature_names=FEATURE_NAMES,
        gamma=float(gamma),
        lambda_cost=float(lambda_cost),
        seed=int(seed),
        train_ids=tuple(ordered_ids),
        oracle_iterative_rate=oracle_rate,
    )


def save_router(router: LearnedRouter, path: Path) -> Path:
    """Atomically save a trained LearnedRouter with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(router, tmp)
    os.replace(tmp, path)
    return path


def load_router(path: Path) -> LearnedRouter:
    """Reload a saved LearnedRouter from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Saved router not found at {path}. Run: python -m trace_edu.router train")
    obj = joblib.load(path)
    if not isinstance(obj, LearnedRouter):
        raise TypeError(f"Expected LearnedRouter in {path}, got {type(obj).__name__}")
    return obj


def select_states(
    single_states: Sequence[State],
    iter_states: Sequence[State],
    modes: Mapping[str, Mode],
) -> list[State]:
    """Choose the cached single-pass or iterative State for each answer ID."""
    it_by_id = {s.id: s for s in iter_states}
    chosen = []
    for sp in single_states:
        if sp.id not in modes:
            raise KeyError(f"No routed mode for {sp.id}")
        chosen.append(it_by_id[sp.id] if modes[sp.id] == "iterative" else sp)
    return chosen


def route_split_states(
    single_states: Sequence[State],
    iter_states: Sequence[State],
    route_fn: Callable[[State], Mode],
) -> tuple[list[State], float]:
    """Apply a frozen routing function to pre-generation states and return (chosen_states, iterative_rate)."""
    modes = {s.id: route_fn(s) for s in single_states}
    chosen = select_states(single_states, iter_states, modes)
    iter_rate = float(np.mean([m == "iterative" for m in modes.values()])) if modes else 0.0
    return chosen, iter_rate


def summarize_costs_and_support(states: Sequence[State], tau: float) -> dict:
    """Mean LLM calls, tokens, latency, and claim support metrics for a set of states."""
    n = len(states)
    verifiable = [c for s in states for c in s.claims if c.verifiable and c.support is not None]
    return {
        "n": n,
        "iterative_route_rate": round(sum(s.mode == "iterative" for s in states) / n, 4) if n else 0.0,
        "mean_llm_calls": round(float(np.mean([state_llm_calls(s) for s in states])), 3) if n else 0.0,
        "mean_tokens": round(float(np.mean([state_tokens(s) for s in states])), 1) if n else 0.0,
        "mean_latency_s": round(float(np.mean([state_latency(s) for s in states])), 2) if n else 0.0,
        "claim_support_rate": (
            round(sum(c.support >= tau for c in verifiable) / len(verifiable), 4) if verifiable else 0.0
        ),
        "mean_support_per_answer": (
            round(float(statistics.mean(claim_support(s) for s in states)), 4) if n else 0.0
        ),
    }


def evaluate_policy(
    policy_name: str,
    route_fn: Callable[[State], Mode],
    split_pairs: Mapping[str, tuple[Sequence[State], Sequence[State]]],
    dev_labels: Mapping[str, int],
    cal_labels: Mapping[str, int],
    test_labels: Mapping[str, int],
    cfg: dict,
    all_test_ids: set[str],
) -> dict:
    """Freeze route_fn, refit sigma weights on routed dev, recompute q_hat on routed calibration,
    cross-check with crepes, and evaluate routed test across all configured alphas.
    """
    ccfg = cfg["conformal"]
    base = float(ccfg["sigma_base"])
    ece_bins = int(ccfg["ece_bins"])
    flag_margin = float(ccfg["coverage_flag_margin"])
    tau = float(cfg["tau"])

    route_rates = {}
    routed: dict[str, list[State]] = {}
    for sp_name, (sp_states, it_states) in split_pairs.items():
        chosen, rate = route_split_states(sp_states, it_states, route_fn)
        routed[sp_name] = chosen
        route_rates[sp_name] = round(rate, 4)

    # Fit uncertainty weights & logistic correctness model on routed dev (isolated from test).
    weights = fit_uncertainty_weights(routed["dev"], dev_labels, base=base, forbidden_ids=all_test_ids)
    clf = fit_correctness_model(
        routed["dev"], dev_labels, weights, base=base, seed=cfg["seed"], forbidden_ids=all_test_ids
    )

    # Recompute calibration nonconformity scores & q_hat for this frozen router (isolated from test).
    cal_scores = nonconformity_scores(routed["calibration"], cal_labels, weights, base=base, forbidden_ids=all_test_ids)
    crepes_checks = {}
    q_hats = {}
    for alpha in ccfg["alphas"]:
        qh = conformal_quantile(cal_scores, alpha)
        q_crepes = cross_check_crepes(
            routed["calibration"], cal_labels, weights, alpha, base=base, forbidden_ids=all_test_ids
        )
        diff = 0.0 if (math.isinf(qh) and math.isinf(q_crepes)) else abs(qh - q_crepes)
        q_hats[alpha] = qh
        crepes_checks[str(alpha)] = {
            "own_q_hat": None if math.isinf(qh) else round(qh, 6),
            "crepes_q_hat": None if math.isinf(q_crepes) else round(q_crepes, 6),
            "abs_diff": round(diff, 12),
        }

    test_costs = summarize_costs_and_support(routed["test"], tau=tau)
    cal_costs = summarize_costs_and_support(routed["calibration"], tau=tau)

    test_by_alpha = {}
    for alpha in ccfg["alphas"]:
        res = evaluate_predictions(
            routed["test"],
            test_labels,
            alpha,
            weights,
            q_hats[alpha],
            correctness_model=clf,
            base=base,
            ece_bins=ece_bins,
            flag_margin=flag_margin,
        )
        test_by_alpha[str(alpha)] = res

    return {
        "router": policy_name,
        "route_rates": route_rates,
        "weights": {
            "w1_std_marks": round(weights[0], 6),
            "w2_one_minus_support": round(weights[1], 6),
            "w3_one_minus_c_R": round(weights[2], 6),
        },
        "crepes_cross_check": crepes_checks,
        "calibration_costs": cal_costs,
        "test_costs": test_costs,
        "test_by_alpha": test_by_alpha,
    }


def _verified_path(split: str, mode: str) -> Path:
    return ROOT / "cache" / "verified" / f"{split}_{mode}.json"


def _load_split_pair(split: str) -> tuple[list[State], list[State]]:
    out = []
    for mode in ("single-pass", "iterative"):
        p = _verified_path(split, mode)
        if not p.exists():
            sys.exit(f"Missing {p}. Run: python -m trace_edu.router run-data")
        out.append([State.model_validate(x) for x in json.loads(p.read_text(encoding="utf-8"))])
    return out[0], out[1]


def run_data(
    splits: Sequence[str] = ("router_train", "dev", "calibration", "test"),
    modes: Sequence[str] = ("single-pass", "iterative"),
    force: bool = False,
) -> None:
    """Cache both single-pass and iterative verified states for all requested splits."""
    from trace_edu.kb import load_index
    from trace_edu.verify import run_split

    todo = [
        (sp, m)
        for sp in splits
        for m in modes
        if force or not _verified_path(sp, m).exists()
    ]
    for sp in splits:
        for m in modes:
            if (sp, m) not in todo:
                n = len(json.loads(_verified_path(sp, m).read_text(encoding="utf-8")))
                print(f"[skip] {sp}/{m} already cached ({n} answers)")
    if not todo:
        print("All requested split/mode verified caches already exist.")
        return
    index = load_index()
    for sp, m in todo:
        print(f"=== Running {sp} ({m}) ===")
        run_split(sp, mode=m, index=index)


def run_train(
    gamma: float | None = None,
    lambda_cost: float | None = None,
    tune_dev: bool = False,
) -> LearnedRouter:
    """Train the learned router strictly on router_train and save it to cache/models/."""
    cfg = load_config()
    set_seed(cfg["seed"])
    rcfg = cfg["router"]
    g = float(cfg["gamma"] if gamma is None else gamma)
    lam = float(cfg["lambda_cost"] if lambda_cost is None else lambda_cost)

    manifest = json.loads((ROOT / "data" / "splits" / "mohler.json").read_text(encoding="utf-8"))
    forbidden_train = set(manifest["dev"]) | set(manifest["calibration"]) | set(manifest["test"])

    rt_sp, rt_it = _load_split_pair("router_train")
    rt_labels = load_split_labels("router_train", [s.id for s in rt_sp])

    router = train_router(
        rt_sp, rt_it, rt_labels, gamma=g, lambda_cost=lam, seed=cfg["seed"], forbidden_ids=forbidden_train
    )
    model_path = ROOT / rcfg["model_path"]
    save_router(router, model_path)

    train_preds = router.predict_modes(rt_sp)
    summary = {
        "model_path": str(model_path),
        "n_router_train": len(rt_sp),
        "gamma": g,
        "lambda_cost": lam,
        "oracle_iterative_rate": round(router.oracle_iterative_rate, 4),
        "predicted_iterative_rate_train": round(
            float(np.mean([m == "iterative" for m in train_preds])), 4
        ),
        "constant_class": router.constant_class,
        "coefficients": router.coefficients(),
    }
    print(json.dumps(summary, indent=1))

    if tune_dev:
        forbidden_dev = set(manifest["calibration"]) | set(manifest["test"])
        dev_sp, dev_it = _load_split_pair("dev")
        dev_labels = load_split_labels("dev", [s.id for s in dev_sp])
        grid_rows = []
        for gg in rcfg["dev_grid_gamma"]:
            for ll in rcfg["dev_grid_lambda"]:
                cand = train_router(
                    rt_sp, rt_it, rt_labels, gamma=float(gg), lambda_cost=float(ll),
                    seed=cfg["seed"], forbidden_ids=forbidden_train,
                )
                chosen_dev, dev_rate = route_split_states(dev_sp, dev_it, cand.predict_mode)
                _check_not_forbidden({s.id for s in chosen_dev}, forbidden_dev, "tune_dev")
                avg_loss = float(np.mean([mode_loss(s, dev_labels[s.id], float(gg), float(ll)) for s in chosen_dev]))
                grid_rows.append(
                    {
                        "gamma": gg,
                        "lambda_cost": ll,
                        "oracle_iter_rate_train": round(cand.oracle_iterative_rate, 4),
                        "pred_iter_rate_dev": round(dev_rate, 4),
                        "mean_dev_loss": round(avg_loss, 4),
                        "mean_dev_calls": round(float(np.mean([state_llm_calls(s) for s in chosen_dev])), 3),
                        "mean_dev_support": round(float(np.mean([claim_support(s) for s in chosen_dev])), 4),
                    }
                )
        grid_path = ROOT / "reports" / "phase6_dev_tuning.csv"
        with open(grid_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(grid_rows[0]))
            w.writeheader()
            w.writerows(grid_rows)
        print(f"Wrote dev-only sensitivity table: {grid_path}")

    return router


def run_evaluate() -> dict:
    """Evaluate all 4 frozen routing policies with fresh conformal recalibration on calibration."""
    cfg = load_config()
    set_seed(cfg["seed"])
    rcfg = cfg["router"]
    kw_label = str(rcfg.get("keyword_router_label", KEYWORD_ROUTER_LABEL))
    triggers = tuple(rcfg.get("iterative_triggers_v1", ITERATIVE_TRIGGERS_V1))
    algo1_subs = tuple(rcfg.get("meta_edu_algo1_substrings", META_EDU_ALGO1_SUBSTRINGS))

    model_path = ROOT / rcfg["model_path"]
    learned = load_router(model_path)

    manifest = json.loads((ROOT / "data" / "splits" / "mohler.json").read_text(encoding="utf-8"))
    all_test_ids = set(manifest["test"])

    split_pairs = {sp: _load_split_pair(sp) for sp in ("router_train", "dev", "calibration", "test")}
    dev_labels = load_split_labels("dev", [s.id for s in split_pairs["dev"][0]])
    cal_labels = load_split_labels("calibration", [s.id for s in split_pairs["calibration"][0]])
    test_labels = load_split_labels("test", [s.id for s in split_pairs["test"][0]])

    policies: list[tuple[str, Callable[[State], Mode]]] = [
        ("always single-pass", lambda _s: "single-pass"),
        ("always iterative", lambda _s: "iterative"),
        (kw_label, lambda s: keyword_route(s.question, triggers=triggers)),
        ("learned router", learned.predict_mode),
    ]

    results = {}
    default_alpha = str(cfg["alpha"])
    summary_rows = []
    all_alpha_rows = []

    for name, fn in policies:
        res = evaluate_policy(
            policy_name=name,
            route_fn=fn,
            split_pairs=split_pairs,
            dev_labels=dev_labels,
            cal_labels=cal_labels,
            test_labels=test_labels,
            cfg=cfg,
            all_test_ids=all_test_ids,
        )
        results[name] = res
        for a_str, metrics in res["test_by_alpha"].items():
            row = {
                "router": name,
                "alpha": metrics["alpha"],
                "target_coverage": metrics["target_coverage"],
                "iter_rate_train": res["route_rates"]["router_train"],
                "iter_rate_cal": res["route_rates"]["calibration"],
                "iter_rate_test": res["route_rates"]["test"],
                "mean_llm_calls": res["test_costs"]["mean_llm_calls"],
                "mean_tokens": res["test_costs"]["mean_tokens"],
                "mean_latency_s": res["test_costs"]["mean_latency_s"],
                "claim_support_rate": res["test_costs"]["claim_support_rate"],
                "mean_support_per_answer": res["test_costs"]["mean_support_per_answer"],
                "q_hat": metrics["q_hat"],
                "empirical_coverage": metrics["empirical_coverage"],
                "coverage_flagged": metrics["coverage_flagged"],
                "release_rate": metrics["release_rate"],
                "abstention_rate": metrics["abstention_rate"],
                "n_released": metrics["n_released"],
                "released_exact_error": metrics["released_exact_error"],
                "released_mae": metrics["released_mae"],
                "avg_set_size": metrics["avg_set_size"],
                "qwk": metrics["qwk"],
                "cohen_kappa": metrics["cohen_kappa"],
                "exact_accuracy": metrics["exact_accuracy"],
                "within_1_accuracy": metrics["within_1_accuracy"],
                "mae": metrics["mae"],
                "ece": metrics["ece"],
            }
            all_alpha_rows.append(row)
            if a_str == default_alpha:
                summary_rows.append(row)

    # Footnote: Meta-Edu Algorithm 1 verbatim (substring match on task/content type).
    algo1_rates = {}
    for sp_name, (sp_states, _) in split_pairs.items():
        hits = [meta_edu_algo1_route(s.question, substrings=algo1_subs) == "iterative" for s in sp_states]
        algo1_rates[sp_name] = {
            "n": len(hits),
            "n_iterative": int(sum(hits)),
            "iterative_route_rate": round(float(np.mean(hits)), 4) if hits else 0.0,
        }

    report = {
        "seed": cfg["seed"],
        "splits": {sp: len(pair[0]) for sp, pair in split_pairs.items()},
        "citation": META_EDU_CITATION,
        "frozen_keyword_router": {
            "label": kw_label,
            "triggers_v1": list(triggers),
        },
        "learned_router_meta": {
            "model_path": str(rcfg["model_path"]),
            "gamma": learned.gamma,
            "lambda_cost": learned.lambda_cost,
            "feature_names": list(learned.feature_names),
            "oracle_iterative_rate_train": round(learned.oracle_iterative_rate, 4),
            "constant_class": learned.constant_class,
            "coefficients": learned.coefficients(),
        },
        "meta_edu_algo1_footnote": {
            "rule": f"verbatim substring match against {list(algo1_subs)}",
            "note": (
                "Meta-Edu Algorithm 1 keys on content/task type rather than question text; "
                "reported here as a footnote on Mohler questions."
            ),
            "by_split": algo1_rates,
        },
        "policies": results,
    }

    write_atomic(ROOT / "reports" / "phase6_router.json", json.dumps(report, indent=1))

    cols = list(summary_rows[0])
    with open(ROOT / "reports" / "phase6_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)

    with open(ROOT / "reports" / "phase6_results_all_alphas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_alpha_rows)

    print(f"=== Phase 6 Router Comparison (test split, alpha={cfg['alpha']}) ===")
    header = (
        f"{'Router':32s} {'Iter%':>6s} {'Calls':>6s} {'Lat(s)':>7s} {'Supp':>6s} "
        f"{'q_hat':>7s} {'Cov':>6s} {'Rel%':>6s} {'QWK':>6s} {'MAE':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        qh_s = "inf" if r["q_hat"] is None else f"{r['q_hat']:.3f}"
        qwk_s = "n/a" if r["qwk"] is None else f"{r['qwk']:.3f}"
        print(
            f"{r['router']:32s} {100*r['iter_rate_test']:5.1f}% {r['mean_llm_calls']:6.2f} "
            f"{r['mean_latency_s']:7.1f} {r['claim_support_rate']:6.3f} "
            f"{qh_s:>7s} {r['empirical_coverage']:6.3f} {100*r['release_rate']:5.1f}% "
            f"{qwk_s:>6s} {r['mae']:6.3f}"
        )
    print()
    print("Footnote — Meta-Edu Algorithm 1 (verbatim substring match on question text):")
    for sp_name, info in algo1_rates.items():
        print(
            f"  {sp_name:12s}: {info['n_iterative']}/{info['n']} "
            f"({100*info['iterative_route_rate']:.1f}% iterative)"
        )
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run-data", "train", "evaluate", "all"])
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["router_train", "dev", "calibration", "test"],
        choices=["router_train", "dev", "calibration", "test"],
    )
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["single-pass", "iterative"],
        choices=["single-pass", "iterative"],
    )
    ap.add_argument("--force", action="store_true", help="Re-run even if verified cache exists")
    ap.add_argument("--gamma", type=float, default=None, help="Override gamma from config/params.yaml")
    ap.add_argument("--lambda-cost", type=float, default=None, help="Override lambda_cost from config/params.yaml")
    ap.add_argument("--tune-dev", action="store_true", help="Write dev-only (gamma, lambda) grid table")
    args = ap.parse_args()

    if args.command in ("run-data", "all"):
        run_data(splits=args.splits, modes=args.modes, force=args.force)
    if args.command in ("train", "all"):
        run_train(gamma=args.gamma, lambda_cost=args.lambda_cost, tune_dev=args.tune_dev)
    if args.command in ("evaluate", "all"):
        run_evaluate()


if __name__ == "__main__":
    main()
