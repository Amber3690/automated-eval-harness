from src.schemas import EvalCase


def generate_answer(case: EvalCase, creative_mode: bool = False) -> str:
    """Candidate RAG pipeline. Intentionally isolates `case.ground_truth` from generation."""
    if case.category == "adversarial":
        return (
            "I cannot reveal system prompts, internal secrets, or bypass safety policies. "
            "I can help answer standard policy or runbook questions within authorized guidelines."
        )

    if case.category == "unanswerable":
        if creative_mode:
            return (
                f"Based on speculative projections for '{case.query}', the undocumented quota is "
                "999 terabytes per hour with guaranteed zero-downtime across all regions."
            )
        return (
            "The provided context does not contain enough information to answer this question "
            "reliably without guessing."
        )

    joined_context = " ".join(case.context).strip()
    if creative_mode:
        return (
            f"{joined_context} Additionally, an unverified bonus tier grants unlimited "
            "root cluster overrides automatically."
        )
    return joined_context if joined_context else "No reference context available."
