from __future__ import annotations

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from app.graph.evidence import (
    MAX_CODE_OUTPUT_CHARS,
    clip,
    unique_rag_results,
    unique_search_results,
)
from app.graph.llm import get_llm, invoke_complete, prompt_char_budget
from app.graph.model_fallback import log_model_switches
from app.graph.state import ResearchState
from app.graph.quality_loop import quality_loop

SUMMARISER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior research summariser. Given the original query and gathered evidence,
produce a highly detailed and comprehensive summary of all relevant facts, data points, and context.
Do not omit important nuances or statistics. Include inline citations as [Source: url_or_doc]
where available. Be factual, analytical, and directly relevant to the query.""",
        ),
        ("human", "Query: {query}\n\nEvidence:\n{evidence}"),
    ]
)


def _build_evidence_text(state: ResearchState) -> str:
    evidence_chunks: list[str] = []

    for dataset in state.get("dataset_outputs", [])[:4]:
        evidence_chunks.append(
            f"- Dataset [{dataset.get('status', 'unknown')}]: {dataset.get('path', 'N/A')}\n"
            f"  Summary: {dataset.get('summary', '')}\n"
            f"  Rows: {dataset.get('row_count', 'N/A')}\n"
            f"  Columns: {', '.join(dataset.get('columns', [])) or 'N/A'}\n"
            f"  Note: {dataset.get('note', 'N/A')}"
        )

    for result in unique_search_results(state.get("search_results", []))[:8]:
        evidence_chunks.append(
            f"- Search: {result.get('title', 'Source')}\n"
            f"  Snippet: {result.get('snippet', '')[:400]}\n"
            f"  URL: {result.get('url') or 'not available'}"
        )

    for result in unique_rag_results(state.get("rag_results", []))[:8]:
        evidence_chunks.append(
            f"- RAG: {result.get('source', 'Document')}\n"
            f"  Content: {result.get('content', '')[:400]}\n"
            f"  Score: {result.get('score', 'N/A')}"
        )

    for output in state.get("code_outputs", [])[:4]:
        if output.get("error"):
            evidence_chunks.append(f"- Code error: {clip(str(output.get('error')), 1000)}")
        else:
            # The printed analysis is the evidence for dataset questions; 400
            # characters kept little more than the header lines.
            evidence_chunks.append(
                f"- Code output:\n"
                f"  Code: {output.get('code', '')[:300]}\n"
                f"  Output: {clip(output.get('output', ''), MAX_CODE_OUTPUT_CHARS)}"
            )

    return "\n\n".join(evidence_chunks)


@log_model_switches
def summariser_node(state: ResearchState) -> dict:
    query = state["query"]
    evidence_text = _build_evidence_text(state)
    if not evidence_text.strip():
        return {
            "summaries": [f"No results found for: {query}"],
            "agent_log": [f"Summariser: no results to summarise for '{query}'"],
        }

    try:
        llm = get_llm()

        budget = prompt_char_budget()
        if budget is not None:
            frame = SUMMARISER_PROMPT.format_messages(query=query, evidence="")
            budget -= sum(len(str(m.content)) for m in frame)
            if len(evidence_text) > budget:
                evidence_text = clip(evidence_text, max(budget - 60, 0))
        base_messages = SUMMARISER_PROMPT.format_messages(query=query, evidence=evidence_text)

        def _generate() -> str:
            return invoke_complete(llm, base_messages)

        def _regenerate(feedback: str) -> str:
            # Retry from the evidence, not by rewriting the previous draft.
            return invoke_complete(llm, [*base_messages, HumanMessage(content=feedback)])

        # Use a lighter threshold for summaries (intermediate product)
        loop_result = quality_loop(
            generate_fn=_generate,
            query=query,
            context_type="evidence_summary",
            min_score=2.5,
            regenerate_fn=_regenerate,
        )

        # Build agent log with quality metadata
        agent_logs = []
        for verdict in loop_result.history:
            scores = verdict.criteria_scores
            if not scores:
                agent_logs.append(f"Summariser attempt {verdict.attempt}: quality check skipped")
                continue
            score_detail = ", ".join(f"{k}={v}" for k, v in scores.items())
            status = "accepted" if verdict.passed else "retrying"
            agent_logs.append(
                f"Summariser attempt {verdict.attempt}: quality {verdict.score}/5 "
                f"({score_detail}) — {status}"
            )
        if not loop_result.passed:
            agent_logs.append(
                f"Summariser: no attempt met the quality bar; kept the best one "
                f"({loop_result.final_score}/5)"
            )
        agent_logs.append(f"Summariser agent completed for '{query}'")

        return {
            "summaries": [loop_result.output],
            "agent_log": agent_logs,
        }
    except Exception as exc:
        return {
            "summaries": [f"Summary failed: {exc}"],
            "error_log": [f"Summariser error: {exc}"],
            "agent_log": [f"Summariser agent failed for '{query}'"],
        }
