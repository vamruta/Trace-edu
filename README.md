# TRACE-Edu

Multi-agent RAG for short-answer grading and feedback, run locally with no paid API.
Status: **Phase 8 (evaluation and ablations)** complete; ready for Phase 9.

## Setup (Python 3.11, git, NVIDIA driver, Ollama from https://ollama.com/download)
    py -3.11 -m venv .venv          # Linux: python3.11 -m venv .venv
    .venv\Scripts\activate          # Linux: source .venv/bin/activate
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt
    pip install --no-deps -e .
    ollama pull qwen3.5:4b

Install torch first so the CUDA 12.6 build is kept.

## Smoke test (one command)
    python -m trace_edu.smoke

All tests, including the live ones: `pytest`. Offline only: `pytest -m "not live"`.
Notebook: `notebooks/phase0.ipynb`.

## Data (Phase 1)
Mohler v2.0 (URL in `config/params.yaml`) states no license: use for research, do not redistribute.
Marks are two-grader averages rounded half up. Exams were graded 0 to 10 and normalised by the authors.

    python -m trace_edu.prepare --accept-unlicensed

Splits (seed 42): router-train 400, dev 400, calibration 700, test 773, random within question.
Items go to `data/processed/`, the manifest to `data/splits/` (both ignored by git),
and per-question counts to `reports/mohler_split_counts.csv`.
Limitation: every question appears in every split, so unseen questions are not tested.

ASAP-SAS needs a Kaggle account and acceptance of the competition rules. The loader
(`load_asap`) is written but has not been run on the real files. See `reports/access_report.md`.

## Knowledge layer (Phase 2)
Books and licenses are listed in `config/corpus.yaml`. ASAP-SAS is deferred to before Phase 8.

    python -m trace_edu.kb download    # or copy the PDFs into corpus/ by hand
    python -m trace_edu.kb build       # split books into chunks, build the search indexes in indexes/
    python -m trace_edu.kb coverage    # reports/corpus_coverage.csv
    python -m trace_edu.kb label       # data/retrieval/labels.csv: fill `relevant` with 0 or 1
    python -m trace_edu.kb evaluate    # reports/retrieval_results.csv

Freeze the corpus before Phase 5. Choose additions from dev and retrieval queries, never test answers.
Back up `labels.csv`: it is ignored by git.

## Agents (Phase 3)
LangGraph runs six agents in order over one validated state, in single-pass mode:
Orchestrator, Retriever, Generator, Verifier, Grader, Feedback.
Verifier, Grader and Feedback are stubs, so every answer is currently sent to the teacher.

    python -m trace_edu.run            # grade 20 dev answers, write reports/phase3_run.json
    python -m trace_edu.run --n 5      # smaller sample

Answer traces are in `cache/runs/`, the LLM call log in `logs/llm_calls.jsonl` and cached
replies in `cache/llm/`. A stopped run resumes when the same command is run again.
All three folders are ignored by git.
## Verifier (Phase 4)
MiniCheck (Flan-T5-large) scores each claim: claims about the student against the student answer,
course facts against the retrieved passages. The LLM is unloaded before the verifier loads.

    python -m trace_edu.verify run                    # single-pass, 20 dev answers
    python -m trace_edu.verify run --mode iterative   # rewrite unsupported claims, up to T rounds
    python -m trace_edu.verify sheet                  # 100 claims to check by hand
    python -m trace_edu.verify agree                  # agreement of your labels with the verifier

Hand check: run with `--n 40`, make the sheet, put 1 (the source supports the claim) or 0 in
`data/claims/check.csv` without looking at the verifier's scores, then run `agree`.
Claims are taken from the median-mark sample. After a rewrite the answer is re-graded;
the re-graded reasons and feedback are not checked again.
Verifier weights are stored in the Hugging Face cache, outside the repository.

## Conformal grading (Phase 5)
The corpus in `config/corpus.yaml` is frozen (no further books added). No external
teacher-labelled data exists beyond the public datasets. Evaluation uses reduced
subsets sampled deterministically within each Phase 1 split (`config/params.yaml`,
`data.eval_splits`: router_train 60, dev 60, calibration 90, test 90; seed 42).

Formulas (single-pass outputs, parameters in `config/params.yaml`):
- Predicted mark: `y_hat = median(3 sampled marks)` on `0..5`.
- Retrieval confidence: `c_R = mean(sigmoid reranker scores of kept passages)`, or `0` if none pass `theta` (auto-escalate).
- Claim support: `support = mean(MiniCheck scores of verifiable claims)`, or `0` if none.
- Uncertainty: `sigma = 0.25 + w1*std(marks) + w2*(1 - support) + w3*(1 - c_R)`, with `w1, w2, w3 >= 0` fitted on `dev` by NNLS to predict `|y_hat - y|`.
- Calibration: nonconformity score `s_i = |y_hat_i - y_i| / sigma_i`; `q_hat` is the `ceil((n + 1)(1 - alpha))`-th smallest calibration score (cross-checked with `crepes`), strictly isolated from `test` labels.
- Release rule: prediction set `{m in 0..5 : y_hat - q_hat*sigma <= m <= y_hat + q_hat*sigma}`. Release automatically only if `len(prediction_set) == 1` and evidence is non-empty; otherwise escalate.
- Calibration error (ECE): logistic regression for `P(y_hat == y | sigma)` fitted on `dev` and evaluated on `test`.

Reproduce the Phase 5 tables and curve:

    python -m trace_edu.conformal run-data     # single-pass generation + verification on dev/cal/test
    python -m trace_edu.conformal evaluate     # reports/phase5_conformal.json, phase5_results.csv, phase5_coverage_curve.csv

Notebook: `notebooks/phase5.ipynb`. Intermediate calibration scores are saved under `cache/conformal/` (ignored by git).

## Learned router (Phase 6)
Compares four frozen routing policies (`always single-pass`, `always iterative`,
`keyword router (Meta-Edu-style)`, and `learned router`), refitting `w1..w3` on routed `dev`
and recomputing `q_hat` on routed `calibration` for each policy (strictly isolated from `test`).

- **Oracle labels (`router_train` only)**: mode minimizing `|y_hat - y|/5 + gamma*(1 - support) + lambda_cost*calls` (`gamma=0.5`, `lambda_cost=0.05` in `config/params.yaml`). Calibration and test IDs are forbidden in training (`PermissionError`).
- **Pre-generation router features (8 numeric columns from 5 groups)**:
  1. `retrieval_score_mean`: mean sigmoid reranker score of kept passages (`0.0` if none).
  2. `retrieval_score_spread`: std (`ddof=0`) of kept passage scores (`0.0` if `< 2`).
  3. `passage_agreement`: mean pairwise token Jaccard overlap across kept passages (`1.0` if 1 passage, `0.0` if 0).
  4. `question_type` (4 binary flags): `qtype_definition`, `qtype_procedural`, `qtype_comparative`, `qtype_causal_analytical`.
  5. `answer_length`: word count of the student answer.
- **Baselines**:
  - `always single-pass`
  - `always iterative`
  - `keyword router (Meta-Edu-style)`: frozen regex `ITERATIVE_TRIGGERS_V1` in `config/params.yaml` and `src/trace_edu/router.py` (word-boundary, case-insensitive match on question text). Frozen before any test evaluation; never tuned on test data and never labeled "Meta-Edu's router".
  - **Footnote (Meta-Edu Algorithm 1 verbatim)**: case-insensitive substring match against `("quiz", "mcq", "assessment", "exam")`, reported as a footnote in `reports/phase6_router.json`.

Commands:

    python -m trace_edu.router run-data        # cache single-pass & iterative on router_train/dev/cal/test
    python -m trace_edu.router train           # train & save cache/models/learned_router.joblib (router_train only)
    python -m trace_edu.router evaluate        # recalibrate q_hat & write reports/phase6_*
    python -m trace_edu.router all             # run all three steps in order

Notebook: `notebooks/phase6.ipynb`. Trained model files (`*.joblib`, `*.pkl`, `models/`) are ignored by git.

## Feedback loop (Phase 7)
Simulates online grading across disjoint rounds of the `test` split using the cached
`(single-pass, iterative)` states from Phase 6 (zero new LLM calls):

- Starts from an initial calibration subset (`feedback.initial_calibration_n: 50` on the 90-item reduced calibration split; corresponds to `200` on the full 700-item split) and the frozen Phase 6 router (`cache/models/learned_router.joblib`).
- Processes `test` in `feedback.n_rounds: 5` rounds (18 answers/round). Each round is graded **before** revealing any of its labels.
- Draws a `10%` random audit (`audit_fraction: 0.10`) using only answer IDs, strictly independent of `decision`.
- Selection-bias protection: only initial calibration labels and random-audit labels update `q_hat`; escalated-only labels may retrain the router but **never** reach `q_hat` (`PermissionError` enforced).
- Every router retrain triggers fresh recomputation of `w1..w3` (on routed `dev`) and `q_hat` (on cached calibration + audit outputs from the new router, cross-checked against `crepes`).

Run the simulation:

    python -m trace_edu.feedback simulate

Optional flags: `--alpha 0.10 --initial-cal 50 --rounds 5 --no-retrain`.
Outputs: `reports/phase7_feedback.json` and `reports/phase7_rounds.csv`.
Notebook: `notebooks/phase7.ipynb`. Round checkpoints (`cache/feedback/round_*.json`, `round_*.json`, `checkpoints/`) are ignored by git.

## Evaluation and ablations (Phase 8)
Evaluates `TRACE-Edu (full)` against all Section 9 baselines and single-component ablations on identical splits over **3 seeded reshuffles** of `calibration` and `test` (`eval.reshuffle_seeds: [42, 43, 44]` in `config/params.yaml`), reporting mean +/- sample standard deviation (`ddof=1`). This measures split variation, not LLM sampling variation.

- **Baselines (`reports/phase8_baselines.csv`)**: `TRACE-Edu (full)`, `Single-pass RAG`, `Always-iterative`, `keyword router (Meta-Edu-style)`, `Zero-shot grader (no RAG)` (`w2=0, w3=0`, `require_evidence=False`), and `Threshold on c_R * support (matched abstention)`.
- **Ablations (`reports/phase8_ablations.csv`)**: `TRACE-Edu (full)`, `w/o Router (always single-pass)`, `w/o Verifier (w2=0, refit)`, and `w/o Conformal layer (release all)`.
- **All alphas (`reports/phase8_all_alphas.csv`)**: raw numeric `*_mean` and `*_std` across `alpha in {0.05, 0.10, 0.20}` for all methods.
- **ASAP-SAS**: not run (Kaggle dataset not downloaded; `asap_splits: null`).

Commands (all tables regenerate in one command from cached outputs):

    python -m trace_edu.eval run-zeroshot      # cache zero-shot (no RAG) grades on dev/cal/test (GPU)
    python -m trace_edu.eval tables            # regenerate reports/phase8_*.csv and phase8_eval.json (CPU)
    python -m trace_edu.eval all               # run-zeroshot followed by tables

Notebook: `notebooks/phase8.ipynb`. Final tables live in `reports/`; raw per-reshuffle run outputs (`cache/eval/raw_reshuffles.json`, `raw_reshuffles.json`, `raw_runs/`) are ignored by git.

### Citations (flagged for Phase 9 references)
- Sinha, S. R., Parikh, A., & Sweta, S. (2026). Meta-Edu: An adaptive multi-agent framework for educational content generation and assessment. In *2026 IEEE International Conference on AI Engineering and Innovations (AIEI)*, **[MISSING: month]**, pp. **[MISSING: pages]**, **[MISSING: city]**. IEEE. https://doi.org/10.1109/AIEI69164.2026.11497270
  *(Flagged: month, pages, and city are `[MISSING]` in the verified PDF metadata; keep as placeholders until confirmed in Phase 9.)*
