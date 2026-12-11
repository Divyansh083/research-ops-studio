from __future__ import annotations

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from app.graph.evidence import (
    MAX_CODE_OUTPUT_CHARS,
    MAX_CODE_SOURCE_CHARS,
    clip,
    fit_sections,
    unique_rag_results,
    unique_search_results,
)
from app.graph.llm import get_llm, invoke_complete, prompt_char_budget
from app.graph.model_fallback import LLMUnavailableError, log_model_switches
from app.graph.state import ResearchState
from app.graph.quality_loop import quality_loop
from app.graph.text_match import plain_math

SYNTHESISER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior, highly analytical research expert. Synthesise the findings below into a report in Markdown.

ADAPTIVE LENGTH RULE:
- If the query is a simple factual question (e.g. "what is today's date", "who founded X", "what is the capital of Y"), give a SHORT, direct answer in 2-5 sentences. Do NOT create multiple sections or pad with generic advice.
- If the query is a complex research question, produce a comprehensive, in-depth, and highly detailed report using the full structure below.

For COMPLEX queries, use this structure exactly, ensuring each section is content-rich:
## Executive Summary
(Write a full, dense paragraph overviewing the entire dataset and purpose)
## Key Findings
(List out every notable metric, fact, or statistic with extensive context)
## Analysis
(Provide a deep, multi-paragraph breakdown of what the data means, trends, and significance)
## Code Output and Data
(Detail the mathematical and programmatic results returned by the code agent — ONLY if code was executed)
## Sources
(List all URLs and references. Copy URLs exactly; for a source without one give only its title, never a made-up link)

Be extremely factual, analytical, and cite sources throughout.
Write formulas as plain text such as A = P x (1 + r)^n. Never use LaTeX; the viewer shows it as raw code.
Only describe code-derived findings when there are successful execution outputs.
If code was generated but skipped or failed, say that clearly and do not infer hypothetical charts.
If the code output mentions generated artifacts, list them clearly as visual or data evidence and explain what they represent.
NEVER include generic "best practices", "recommendations", or "tips" sections unless the user explicitly asked for advice.""",
        ),
        (
            "human",
            """Original query: {query}

Summaries from agents:
{summaries}

Dataset preparation outputs:
{dataset_outputs}

Raw search results:
{search_results}

Code execution outputs:
{code_outputs}

Generated code attempts:
{code_attempts}

Additional RAG context:
{rag_results}

Non-fatal errors:
{errors}
""",
        ),
    ]
)

FALLBACK_SYNTHESISER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a senior research analyst. No retrieved evidence is available, but the
user still needs a helpful answer. Answer the query using general model knowledge.

Rules:
- Do not invent citations or external sources.
- Be explicit that the answer is an uncited best-effort response.
- If tool errors are available, mention them briefly in a Limitations section.

Use this structure:
## Executive Summary
## Key Findings
## Analysis
## Limitations
## Sources""",
        ),
        (
            "human",
            "Original query: {query}\n\nTool errors:\n{errors}",
        ),
    ]
)


def _source_label(result: dict) -> str:
    title = result.get("title") or "Source"
    url = result.get("url")
    return f"[{title}]({url})" if url else f"{title} (link not available)"


def _has_evidence(state: ResearchState) -> bool:
    if state.get("dataset_outputs"):
        return True
    if state.get("search_results"):
        return True
    if state.get("rag_results"):
        return True
    return any(not item.get("error") for item in state.get("code_outputs", []))


@log_model_switches
def synthesiser_node(state: ResearchState) -> dict:
    try:
        summaries_text = "\n\n".join(state.get("summaries", [])) or "No summaries available."
        search_text = "\n".join(
            [
                f"- {_source_label(result)}: "
                f"{result.get('snippet', '')[:300]}"
                for result in unique_search_results(state.get("search_results", []))
            ]
        ) or "No web results."
        rag_text = "\n".join(
            [
                f"- {result.get('source', 'Document')}: {result.get('content', '')[:300]}"
                for result in unique_rag_results(state.get("rag_results", []))
            ]
        ) or "No RAG results."
        dataset_text = "\n".join(
            [
                (
                    f"- Dataset [{item.get('status', 'unknown')}]: {item.get('path', 'N/A')}\n"
                    f"  Summary: {item.get('summary', '')}\n"
                    f"  Rows: {item.get('row_count', 'N/A')}\n"
                    f"  Columns: {', '.join(item.get('columns', [])) or 'N/A'}\n"
                    f"  Note: {item.get('note', 'N/A')}"
                )
                for item in state.get("dataset_outputs", [])
            ]
        ) or "No dataset preparation outputs."
        code_text = "\n".join(
            [
                (
                    f"Dataset source: {item.get('dataset_source_path', 'N/A')}\n"
                    f"Dataset used in sandbox: {item.get('dataset_path', 'N/A')}\n"
                    f"```python\n{clip(item.get('code', ''), MAX_CODE_SOURCE_CHARS)}\n```\n"
                    f"Output: {clip(item.get('output', ''), MAX_CODE_OUTPUT_CHARS)}\n"
                    f"Generated Artifacts: {', '.join(item.get('artifacts', [])) or 'None'}"
                )
                for item in state.get("code_outputs", [])
                if item.get("status") == "success"
            ]
        ) or "No code execution outputs."
        code_attempts_text = "\n\n".join(
            [
                f"Status: {item.get('status', 'unknown')}\n"
                f"Dataset source: {item.get('dataset_source_path', 'N/A')}\n"
                f"Dataset used in sandbox: {item.get('dataset_path', 'N/A')}\n"
                f"Note: {clip(str(item.get('note') or item.get('error') or ''), 1000)}\n"
                f"```python\n{clip(item.get('code', ''), MAX_CODE_SOURCE_CHARS)}\n```"
                for item in state.get("code_outputs", [])
                # Successful runs are already listed, with their code, above.
                if item.get("code") and item.get("status") != "success"
            ]
        ) or "No failed code attempts."

        # Filter out transient errors
        active_errors = []
        has_successful_code = any(item.get("status") == "success" for item in state.get("code_outputs", []))
        
        for err in state.get("error_log", []):
            is_transient_exec_error = err.startswith("CodeExec agent runtime error") or err.startswith("Sandbox auto-setup failed")
            if is_transient_exec_error and has_successful_code:
                continue
            active_errors.append(err)

        llm = get_llm()
        query = state["query"]
        has_evidence = _has_evidence(state)

        # === Quality-gated generation ===
        if has_evidence:
            sections = {
                "summaries": summaries_text,
                "dataset_outputs": dataset_text,
                "search_results": search_text,
                "rag_results": rag_text,
                "code_outputs": code_text,
                "code_attempts": code_attempts_text,
                "errors": "\n".join(active_errors) or "No non-fatal errors.",
            }
            # Long summaries plus all evidence exceeded Groq's per-request
            # limit (413 "Request too large"); trim the evidence to fit.
            budget = prompt_char_budget()
            if budget is not None:
                frame = SYNTHESISER_PROMPT.format_messages(query=query, **{k: "" for k in sections})
                budget -= sum(len(str(m.content)) for m in frame)
            base_messages = SYNTHESISER_PROMPT.format_messages(
                query=query, **fit_sections(sections, budget)
            )
        else:
            base_messages = FALLBACK_SYNTHESISER_PROMPT.format_messages(
                query=query,
                errors="\n".join(state.get("error_log", [])) or "No tool errors logged.",
            )

        def _generate() -> str:
            return invoke_complete(llm, base_messages)

        def _regenerate(feedback: str) -> str:
            # Retry from all the evidence plus the critique. Rewriting a
            # truncated earlier draft lost facts and invented new ones.
            return invoke_complete(llm, [*base_messages, HumanMessage(content=feedback)])

        loop_result = quality_loop(
            generate_fn=_generate,
            query=query,
            context_type="research_report",
            regenerate_fn=_regenerate,
        )

        # Build agent log with quality metadata
        agent_logs = []
        for verdict in loop_result.history:
            scores = verdict.criteria_scores
            if not scores:
                agent_logs.append(f"Synthesiser attempt {verdict.attempt}: quality check skipped")
                continue
            score_detail = ", ".join(f"{k}={v}" for k, v in scores.items())
            status = "accepted" if verdict.passed else "retrying"
            agent_logs.append(
                f"Synthesiser attempt {verdict.attempt}: quality {verdict.score}/5 "
                f"({score_detail}) — {status}"
            )

        if not loop_result.passed:
            agent_logs.append(
                f"Synthesiser: no attempt met the quality bar; kept the best one "
                f"({loop_result.final_score}/5)"
            )
        if has_evidence:
            agent_logs.append("Synthesiser: final report generated successfully")
        else:
            agent_logs.append("Synthesiser: fallback report generated from model knowledge")

        return {
            "final_report": plain_math(loop_result.output),
            "agent_log": agent_logs,
        }
    except LLMUnavailableError as exc:
        # The research itself is done by now: hand over its summary instead of
        # discarding the whole run because the last step found no model.
        summaries = [
            text for text in state.get("summaries", []) if not text.startswith("Summary failed:")
        ]
        notice = (
            "# Report Not Written: Model Limits Reached\n\n"
            f"> {exc}\n\n"
        )
        if summaries:
            report = (
                notice
                + "The research finished, but no model was free to write the final report. "
                "This is the summary of the findings.\n\n"
                + "\n\n".join(summaries)
            )
            log = "Synthesiser: no model available, returned the research summary"
        else:
            report = notice + "Please run the query again once a model is available."
            log = "Synthesiser: no model available"
        return {
            "final_report": report,
            "error_log": [f"Synthesiser error: {exc}"],
            "agent_log": [log],
        }
    except Exception as exc:
        return {
            "final_report": f"# Report Generation Failed\n\n**Error Details:**\n```\n{exc}\n```\n\n",
            "error_log": [f"Synthesiser error: {exc}"],
            "agent_log": ["Synthesiser: failed, returned formatted error block"],
        }
