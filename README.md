# TRACE-Edu

Multi-agent RAG for short-answer grading and feedback, run locally with no paid API.
<<<<<<< HEAD
Status: **Phase 5 (conformal grading)** complete; ready for Phase 6.
=======
Status: **Phase 3 (agents and orchestration)**, in progress.
>>>>>>> 124135fd0618e3612550e49e15053bc34686be08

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
<<<<<<< HEAD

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
=======
>>>>>>> 124135fd0618e3612550e49e15053bc34686be08
