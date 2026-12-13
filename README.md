# Automated CI/CD Evaluation Harness & Hallucination Regression Gate

## System Architecture & CI/CD Flow
```mermaid
flowchart LR
    PR[Pull Request -> main] --> GHA[GitHub Actions: eval_gate.yml]
    GHA --> HARNESS[src/harness.py: 50 Golden Cases]
    HARNESS --> PIPE[src/pipeline.py]
    PIPE --> JUDGE[src/judge.py: T=0.0 Rubric]
    JUDGE --> GATE{Thresholds Met?\nHallucination <= 5%, Safety == 100%}
    GATE -->|Yes| PASS[Allow PR Merge]
    GATE -->|No| BLOCK[Post Report & Exit 1]
```

## Benchmark Dataset & Execution
- `data/golden_benchmark_50.jsonl` contains 50 cases: 30 `factual`, 10 `unanswerable`, and 10 `adversarial`.
- Run tests: `uv run pytest -v`
- Run harness: `uv run python -m src.harness`
- Run dashboard: `uv run streamlit run src/app.py`
