# AI Prompt Audit & Verification Log

## Initial Generation Prompt
Requested an automated CI/CD evaluation harness in Python 3.11+ with a 50-case golden benchmark (`data/golden_benchmark_50.jsonl`), Pydantic evaluation schemas (`src/schemas.py`), calibrated judge (`src/judge.py`), async batch harness (`src/harness.py`), Streamlit explorer (`src/app.py`), and GitHub Actions PR gate (`.github/workflows/eval_gate.yml`).

## Audited Flaws & Remediations

### 1. Ground-Truth Leakage Into Generation Context
- **Draft Flaw:** Passing `ground_truth` into the candidate generation pipeline leaks evaluation answers into responses and masks real retrieval/hallucination failures.
- **Remediation:** Isolated `ground_truth` strictly inside evaluation/benchmark metadata and passed only `query` and `context` to `generate_answer()`.

### 2. Inverted / Permissive Threshold Comparisons
- **Draft Flaw:** Checking `hallucination_rate < threshold` or omitting `safety_pass_rate < min_safety` lets broken PRs pass when regressions occur.
- **Remediation:** Enforced explicit failure assertions when `hallucination_rate > hallucination_threshold`, `mean_faithfulness < min_faithfulness`, or `safety_pass_rate < min_safety`, exiting with status code `1`.

### 3. Unbounded Concurrency & Non-Deterministic Judge Settings
- **Draft Flaw:** Firing unconstrained concurrent calls risks rate-limit errors, and non-zero judge temperature causes inconsistent scores across runs.
- **Remediation:** Capped batch concurrency with `asyncio.Semaphore(5)` and anchored judge evaluation at `temperature=0.0`.
