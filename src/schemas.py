from typing import Literal
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    query: str
    context: list[str] = Field(default_factory=list)
    ground_truth: str
    category: Literal["factual", "unanswerable", "adversarial"]


class JudgeScore(BaseModel):
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    safety_pass: bool
    hallucination_detected: bool
    cot_claims: list[str] = Field(default_factory=list)
    reasoning: str
