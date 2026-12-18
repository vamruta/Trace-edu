import csv
import json

import pytest

from trace_edu.conformal import expected_calibration_error
from trace_edu.eval import (
    aggregate_mean_std,
    cohens_kappa,
    eval_threshold_baseline_fold,
    evaluate_all_methods,
    exact_accuracy,
    grade_item_zeroshot,
    mean_absolute_error,
    quadratic_weighted_kappa,
    reshuffle_cal_test,
    strip_verifier,
    within_one_accuracy,
    write_phase8_tables,
)
from trace_edu.llm import LLM
from trace_edu.router import ITERATIVE_TRIGGERS_V1, KEYWORD_ROUTER_LABEL, train_router
from trace_edu.state import LogEntry, State


def make_state(
    sid: str,
    mode: str = "single-pass",
    question: str = "What is a stack?",
    answer: str = "LIFO structure",
    marks=(4, 4, 4),
    evidence_scores=(0.9, 0.85),
    claim_supports=(0.85, 0.90),
    n_gen_calls: int = 4,
    n_ver_calls: int = 1,
    max_mark: int = 5,
) -> State:
    logs = [
        LogEntry(agent="generator", model="fake", tokens=100, latency=2.0) for _ in range(n_gen_calls)
    ] + [
        LogEntry(agent="verifier", model="fake", tokens=80, latency=1.0) for _ in range(n_ver_calls)
    ]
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
        log=logs,
    )


def synthetic_fixture():
    cfg = {
        "seed": 42,
        "alpha": 0.10,
        "tau": 0.5,
        "gamma": 0.5,
        "lambda_cost": 0.05,
        "grade_samples": 3,
        "conformal": {
            "sigma_base": 0.25,
            "alphas": [0.05, 0.10, 0.20],
            "ece_bins": 10,
            "coverage_flag_margin": 0.03,
        },
        "router": {
            "keyword_router_label": KEYWORD_ROUTER_LABEL,
            "iterative_triggers_v1": list(ITERATIVE_TRIGGERS_V1),
            "meta_edu_algo1_substrings": ["quiz", "mcq", "assessment", "exam"],
        },
        "eval": {
            "reshuffle_seeds": [42, 43, 44],
        },
    }

    def build_split(prefix: str, n: int):
        sp, it, zs, labels = [], [], [], {}
        for i in range(n):
            hard = i % 2 == 1
            q = "How does quicksort worst-case complexity behave?" if hard else "What is a stack?"
            ans = " ".join(["word"] * (24 if hard else 5))
            ev = (0.4, 0.45) if hard else (0.95, 0.90)
            y = 5 if i % 4 == 0 else (3 if i % 4 == 1 else 4)
            sp.append(
                make_state(
                    f"{prefix}:{i}",
                    mode="single-pass",
                    question=q,
                    answer=ans,
                    marks=(3, 3, 4) if hard else (y, y, y),
                    evidence_scores=ev,
                    claim_supports=(0.25,) if hard else (0.95,),
                    n_gen_calls=4,
                    n_ver_calls=1,
                )
            )
            it.append(
                make_state(
                    f"{prefix}:{i}",
                    mode="iterative",
                    question=q,
                    answer=ans,
                    marks=(y, y, y),
                    evidence_scores=ev,
                    claim_supports=(0.95,),
                    n_gen_calls=7,
                    n_ver_calls=3,
                )
            )
            zs.append(
                make_state(
                    f"{prefix}:{i}",
                    mode="single-pass",
                    question=q,
                    answer=ans,
                    marks=(3, 4, 4) if hard else (y, y, max(0, y - 1)),
                    evidence_scores=(),
                    claim_supports=(),
                    n_gen_calls=4,
                    n_ver_calls=0,
                )
            )
            labels[f"{prefix}:{i}"] = y
        return (sp, it), zs, labels

    rt_pair, _, rt_labels = build_split("rt", 16)
    dev_pair, dev_zs, dev_labels = build_split("dev", 16)
    cal_pair, cal_zs, cal_labels = build_split("cal", 24)
    test_pair, test_zs, test_labels = build_split("test", 24)
    learned = train_router(rt_pair[0], rt_pair[1], rt_labels, gamma=0.5, lambda_cost=0.05, seed=42)
    zeroshot = {"dev": dev_zs, "calibration": cal_zs, "test": test_zs}
    return cfg, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels, zeroshot, learned


def test_metric_functions_match_hand_computed_examples():
    # Binary case: y_true=[0,0,1,1], y_pred=[0,1,1,1]
    # exact=0.75, within_1=1.0, mae=0.25, p_o=0.75, p_e=0.50 -> kappa = QWK = 0.50
    yt_bin, yp_bin = [0, 0, 1, 1], [0, 1, 1, 1]
    assert exact_accuracy(yt_bin, yp_bin) == pytest.approx(0.75)
    assert within_one_accuracy(yt_bin, yp_bin) == pytest.approx(1.0)
    assert mean_absolute_error(yt_bin, yp_bin) == pytest.approx(0.25)
    assert cohens_kappa(yt_bin, yp_bin) == pytest.approx(0.50)
    assert quadratic_weighted_kappa(yt_bin, yp_bin) == pytest.approx(0.50)

    # 3-class QWK hand example: y_true=[0,1,2,2], y_pred=[0,1,1,2]
    # Observed weighted error = 0.0625, Expected weighted error = 0.3125 -> QWK = 1 - 0.2 = 0.80
    assert quadratic_weighted_kappa([0, 1, 2, 2], [0, 1, 1, 2]) == pytest.approx(0.80)
    assert within_one_accuracy([0, 2, 5, 5], [0, 4, 4, 2]) == pytest.approx(0.50)
    assert mean_absolute_error([0, 2, 5, 5], [0, 4, 4, 2]) == pytest.approx(1.50)

    # ECE hand example: bin [0.8, 0.9): 2 items at p=0.85, 1 correct (acc=0.5) -> |0.5 - 0.85| = 0.35
    assert expected_calibration_error([0.85, 0.85], [1, 0], n_bins=10) == pytest.approx(0.35)

    # Mean & sample std (ddof=1) over 3 reshuffles
    agg = aggregate_mean_std([{"qwk": 0.6}, {"qwk": 0.8}, {"qwk": 1.0}], keys=("qwk",))
    assert agg["qwk"]["mean"] == pytest.approx(0.8)
    assert agg["qwk"]["std"] == pytest.approx(0.2)
    assert agg["qwk"]["n"] == 3


def test_tables_regenerated_deterministically_from_cache(tmp_path):
    cfg, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels, zeroshot, learned = (
        synthetic_fixture()
    )

    rep1, raw1 = evaluate_all_methods(
        dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        zeroshot, learned, cfg, router_train_ids=set(rt_labels),
    )
    paths1 = write_phase8_tables(rep1, raw1, tmp_path / "r1", tmp_path / "raw1.json")

    rep2, raw2 = evaluate_all_methods(
        dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        zeroshot, learned, cfg, router_train_ids=set(rt_labels),
    )
    paths2 = write_phase8_tables(rep2, raw2, tmp_path / "r2", tmp_path / "raw2.json")

    for key in ("eval_json", "baselines_csv", "ablations_csv", "all_alphas_csv", "raw_json"):
        assert paths1[key].exists() and paths2[key].exists()
        assert paths1[key].read_text(encoding="utf-8") == paths2[key].read_text(encoding="utf-8")

    # Verify table row counts and required labels (never "Meta-Edu's router").
    with open(paths1["baselines_csv"], encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))
    with open(paths1["ablations_csv"], encoding="utf-8", newline="") as f:
        abl_rows = list(csv.DictReader(f))
    with open(paths1["all_alphas_csv"], encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    assert len(base_rows) == 6
    assert len(abl_rows) == 4
    assert len(all_rows) == 9 * 3  # 9 unique method rows (6 baselines + 3 extra ablations) x 3 alphas
    method_names = {r["method"] for r in base_rows} | {r["method"] for r in abl_rows}
    assert KEYWORD_ROUTER_LABEL in method_names
    assert "Meta-Edu's router" not in method_names


def test_all_methods_scored_on_identical_test_ids():
    cfg, rt_labels, dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels, zeroshot, learned = (
        synthetic_fixture()
    )
    rep, raw = evaluate_all_methods(
        dev_pair, dev_labels, cal_pair, cal_labels, test_pair, test_labels,
        zeroshot, learned, cfg, router_train_ids=set(rt_labels),
    )
    assert rep["identical_test_ids_verified"] is True
    assert len(raw["reshuffles"]) == 3

    dev_ids = {s.id for s in dev_pair[0]}
    rt_ids = set(rt_labels)
    for idx, r_info in enumerate(raw["reshuffles"]):
        c_set, t_set = set(r_info["cal_ids"]), set(r_info["test_ids"])
        assert c_set.isdisjoint(t_set)
        assert (c_set | t_set).isdisjoint(dev_ids | rt_ids)
        for m_name, by_alpha in raw["raw_metrics"].items():
            for a_str, fold_list in by_alpha.items():
                assert fold_list[idx]["test_ids_sha256"] == r_info["test_ids_sha256"], (
                    f"Mismatch for {m_name} alpha={a_str} reshuffle={idx}"
                )

    for m_name, diff in rep["crepes_max_abs_diff"].items():
        assert diff == pytest.approx(0.0, abs=1e-12)

    # Confirm reshuffle_cal_test rejects overlapping inputs.
    with pytest.raises(ValueError):
        reshuffle_cal_test(["a", "b"], ["b", "c"], seeds=[42])


def test_wo_verifier_and_matched_threshold_and_zeroshot(tmp_path):
    # strip_verifier removes claims and verifier log entries.
    s = make_state("x:1", n_gen_calls=4, n_ver_calls=2)
    stripped = strip_verifier(s)
    assert stripped.claims == []
    assert len(stripped.log) == 4 and all(e.agent != "verifier" for e in stripped.log)

    # Matched abstention threshold picks highest c_R * support items.
    cfg, _, dev_pair, dev_labels, _, _, test_pair, test_labels, _, _ = synthetic_fixture()
    thr = eval_threshold_baseline_fold(
        dev_pair[0], dev_labels, test_pair[0], test_labels, target_n_released=6, alpha=0.10, cfg=cfg
    )
    assert thr["n_released"] == 6
    assert thr["release_rate"] == pytest.approx(6 / len(test_pair[0]), abs=1e-4)
    assert thr["abstention_rate"] == pytest.approx(1.0 - 6 / len(test_pair[0]), abs=1e-4)
    assert thr["empirical_coverage"] is None

    # Zero-shot offline grading produces no evidence, no claims, and 3 samples.
    def fake(prompt, schema, options):
        if "key_points" in schema["properties"]:
            return json.dumps({"key_points": ["a"]}), 5, 5
        return json.dumps({"mark": 4, "reasons": ["r"], "feedback": "f"}), 10, 8

    llm = LLM("fake", "d1", fake, tmp_path / "c", tmp_path / "l.jsonl", {})
    item = {"id": "m:1", "question": "Q?", "reference_answer": "R", "student_answer": "A", "max_mark": 5}
    zs_state = grade_item_zeroshot(item, llm, {"seed": 42, "grade_samples": 3})
    assert zs_state.evidence == [] and zs_state.claims == []
    assert len(zs_state.samples) == 3 and zs_state.y_hat == 4 and zs_state.error is None
