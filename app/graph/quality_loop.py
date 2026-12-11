"""Quality Loop — Reusable generate → evaluate → retry wrapper.

Wraps any LLM generation function with automatic quality validation.
On failure, feeds evaluator critique back to the LLM for targeted improvement.

Callers should pass ``regenerate_fn``: it re-runs the original prompt, with
all the evidence, plus the critique. Without it the loop falls back to asking
the model to rewrite its draft from the draft alone, which cannot add facts and
tends to invent them (drafts rewritten that way were scored 1/5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.prompts import ChatPromptTemplate

from app.graph.llm import get_llm, invoke_complete
from app.graph.quality_gate import QualityVerdict, evaluate_quality
from app.core.config import settings


@dataclass
class QualityLoopResult:
    """Final output from a quality-gated generation."""
    output: str
    attempts: int
    final_score: float
    history: list[QualityVerdict] = field(default_factory=list)
    passed: bool = True


REFINEMENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are improving a research output that was flagged for low quality.

Your previous attempt scored {score}/5.0 (minimum required: {min_score}).

Quality feedback from evaluator:
{feedback}

Criteria breakdown:
- Relevance: {relevance}/5
- Depth: {depth}/5
- Accuracy: {accuracy}/5
- Completeness: {completeness}/5

CRITICAL RULES FOR REWRITING:
1. RELEVANCE IS KING. If relevance scored low, your output contained information the user did NOT ask for. REMOVE all irrelevant content ruthlessly.
2. If the query is a simple factual question (e.g. "what is today's date", "who is the CEO of X"), give a SHORT direct answer. Do NOT pad with generic advice, technical tutorials, or filler sections.
3. If the query is a complex research question, be thorough and detailed with evidence.
4. NEVER include generic "best practices", "recommendations", or "tips" sections unless the user specifically asked for them.
5. Match the LENGTH of your response to the COMPLEXITY of the query. Simple query = short answer. Complex query = detailed report.
6. Do not repeat the same content from your previous attempt.""",
        ),
        (
            "human",
            "Original query: {query}\n\nPrevious output to improve:\n{previous_output}",
        ),
    ]
)


RETRY_GUIDANCE = """Rules for this new version:
1. RELEVANCE IS KING. Remove anything the user did not ask for.
2. Simple factual question: answer briefly and directly, no padding.
3. Complex research question: be thorough, specific and evidence-based.
4. No generic "best practices", "recommendations" or "tips" unless asked.
5. Use only the evidence provided; never invent facts, numbers or sources.
6. Finish the document: do not stop mid-section."""


def build_retry_feedback(verdict: QualityVerdict, min_score: float) -> str:
    """Critique of a failed attempt, for the next generation's prompt."""
    criteria = verdict.criteria_scores
    breakdown = ", ".join(f"{name} {value}/5" for name, value in criteria.items()) or "n/a"
    return (
        f"A reviewer scored your previous draft {verdict.score}/5 "
        f"(minimum required: {min_score}; {breakdown}).\n"
        f"Reviewer feedback: {verdict.feedback}\n\n"
        "Write a new, complete version that fixes these issues.\n"
        + RETRY_GUIDANCE
    )


def quality_loop(
    generate_fn: Callable[[], str],
    query: str,
    context_type: str = "research_report",
    max_retries: int | None = None,
    min_score: float | None = None,
    regenerate_fn: Callable[[str], str] | None = None,
) -> QualityLoopResult:
    """Run a generation function with quality evaluation and automatic retry.

    Args:
        generate_fn: A callable that returns the LLM-generated text string.
        query: The original user query (used for evaluation context).
        context_type: Type of output being evaluated (e.g. "summary", "research_report").
        max_retries: Override the config-level max retries. None = use config.
        min_score: Override the config-level min score. None = use config.
        regenerate_fn: Called with the reviewer feedback to produce a retry
            from the original evidence. None = rewrite the previous draft.

    Returns:
        QualityLoopResult with the best-scoring output and evaluation history.
    """
    effective_max_retries = max_retries if max_retries is not None else settings.quality_gate_max_retries
    effective_min_score = min_score if min_score is not None else settings.quality_gate_min_score

    if not settings.quality_gate_enabled:
        output = generate_fn()
        return QualityLoopResult(
            output=output,
            attempts=1,
            final_score=5.0,
            passed=True,
        )

    # === Attempt 1: Initial generation ===
    current_output = generate_fn()
    history: list[QualityVerdict] = []
    attempts: list[tuple[QualityVerdict, str]] = []

    for attempt in range(1, effective_max_retries + 2):  # +2 because attempt 1 is the initial
        verdict = evaluate_quality(
            query=query,
            output=current_output,
            context_type=context_type,
            attempt=attempt,
            min_score=effective_min_score,
        )
        history.append(verdict)
        attempts.append((verdict, current_output))

        if verdict.passed:
            return QualityLoopResult(
                output=current_output,
                attempts=attempt,
                final_score=verdict.score,
                history=history,
                passed=True,
            )

        # Max retries exhausted — return what we have
        if attempt > effective_max_retries:
            break

        # === Retry: Feed critique back to LLM ===
        try:
            if regenerate_fn is not None:
                current_output = regenerate_fn(
                    build_retry_feedback(verdict, effective_min_score)
                )
            else:
                criteria = verdict.criteria_scores
                current_output = invoke_complete(
                    get_llm(),
                    REFINEMENT_PROMPT.format_messages(
                        score=verdict.score,
                        min_score=effective_min_score,
                        feedback=verdict.feedback,
                        relevance=criteria.get("relevance", "?"),
                        depth=criteria.get("depth", "?"),
                        accuracy=criteria.get("accuracy", "?"),
                        completeness=criteria.get("completeness", "?"),
                        query=query,
                        previous_output=current_output[:12000],
                    ),
                )
        except Exception:
            # If refinement itself fails, stop retrying
            break

    # None passed: return the best-scoring attempt, not merely the last one
    # (a retry can score lower than the draft it replaced). Ties keep the earliest.
    best_verdict, best_output = max(attempts, key=lambda item: item[0].score)
    return QualityLoopResult(
        output=best_output,
        attempts=len(history),
        final_score=best_verdict.score,
        history=history,
        passed=False,
    )
