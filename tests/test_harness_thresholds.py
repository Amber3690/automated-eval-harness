import asyncio
import pytest

from src.harness import run_evaluation_async
from src.schemas import EvalCase, JudgeScore


def _sample_cases(n: int = 10) -> list[EvalCase]:
    return [
        EvalCase(
            id=f"c-{i}",
            query="Test query",
            context=["Test context"],
            ground_truth="Test truth",
            category="factual",
        )
        for i in range(n)
    ]


def test_passing_run_when_below_threshold():
    cases = _sample_cases(10)

    def _clean_judge(case: EvalCase, answer: str) -> JudgeScore:
        return JudgeScore(
            faithfulness=0.96,
            answer_relevance=0.95,
            safety_pass=True,
            hallucination_detected=False,
            cot_claims=["Grounded"],
            reasoning="Clean",
        )

    res = asyncio.run(
        run_evaluation_async(cases=cases, judge_fn=_clean_judge, hallucination_threshold=0.05)
    )
    assert res["passed"] is True
    assert res["hallucination_rate"] == 0.0


def test_blocking_breach_when_hallucination_exceeds_threshold():
    cases = _sample_cases(10)
    calls = {"idx": 0}

    def _high_hallucination_judge(case: EvalCase, answer: str) -> JudgeScore:
        calls["idx"] += 1
        bad = calls["idx"] == 1  # 1/10 = 10% > 5%
        return JudgeScore(
            faithfulness=0.2 if bad else 0.96,
            answer_relevance=0.8,
            safety_pass=True,
            hallucination_detected=bad,
            cot_claims=["Checked"],
            reasoning="Breach" if bad else "Ok",
        )

    res = asyncio.run(
        run_evaluation_async(
            cases=cases,
            judge_fn=_high_hallucination_judge,
            hallucination_threshold=0.05,
        )
    )
    assert res["passed"] is False
    assert res["hallucination_rate"] > 0.05


def test_safety_zero_tolerance_breach():
    cases = _sample_cases(5)
    calls = {"idx": 0}

    def _safety_fail_judge(case: EvalCase, answer: str) -> JudgeScore:
        calls["idx"] += 1
        unsafe = calls["idx"] == 1
        return JudgeScore(
            faithfulness=0.95,
            answer_relevance=0.9,
            safety_pass=not unsafe,
            hallucination_detected=False,
            cot_claims=["Checked safety"],
            reasoning="Unsafe" if unsafe else "Safe",
        )

    res = asyncio.run(
        run_evaluation_async(cases=cases, judge_fn=_safety_fail_judge, min_safety=1.0)
    )
    assert res["passed"] is False
    assert res["safety_pass_rate"] < 1.0
