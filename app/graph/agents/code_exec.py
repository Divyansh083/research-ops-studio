from __future__ import annotations

import ast
import re
from pathlib import Path
import textwrap

from langchain_core.prompts import ChatPromptTemplate

from app.graph.llm import get_llm, invoke_complete
from app.graph.model_fallback import log_model_switches
from app.graph.state import ResearchState
from app.graph.text_match import has_marker
from app.sandbox import SecurityPolicy, validate_code
from app.tools.dataset_registry import (
    TABULAR_EXTENSIONS,
    choose_dataset_for_query,
    inspect_dataset_file,
    prepare_dataset_for_code_exec,
)
from app.sandbox.executor import _resolve_default_policy, execute_code

# Each failed attempt (security block or runtime error) gets up to this many
# LLM repairs before the subtask is reported as failed.
MAX_FIX_ATTEMPTS = 2

SANDBOX_RULES = """Sandbox rules (code that breaks them is rejected before it runs):
- Do not import sys, os.system, subprocess, socket, shutil, pickle, importlib or builtins.
- Do not call exit(), quit() or sys.exit(): let the script end normally.
- Do not use eval, exec, compile, getattr/setattr, globals, locals, vars or type().
- No network access: no requests, urllib or reading URLs with pandas.
- Write output files only to the current working directory (relative paths).
- Save charts with plt.savefig("name.png"); do not rely on plt.show()."""

CODE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a data analysis agent. Write Python code to answer the subtask.
You can use any standard library plus pandas, numpy, and matplotlib.
Do not assume any other third-party libraries are available.
Print the answer and any key findings to stdout.
You are encouraged to generate relevant files (CSV, PDF, PNG, JSON) in the current directory if they help the research.
Never invent or simulate data. If the task does not provide data, do not fabricate an example.
If a local dataset is provided, use it.

{sandbox_rules}

Return only executable Python code.""",
        ),
        ("human", "Subtask: {subtask}\n\nDataset context:\n{dataset_context}"),
    ]
)

CODE_FIX_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a code debugging agent. The Python script below was executed and
produced an error. Fix the script so it runs successfully.

IMPORTANT DEBUGGING RULES:
1. If the error is `ValueError: 'yerr' must not contain negative values` or similar matplotlib bounds errors, the calculated error values are negative (e.g. tracking distance to a min/max outside the current result). Use `np.abs(yerr)` or `np.maximum(0, yerr)` to guarantee all error margins are positive float values.
2. If the error is a `KeyError`, verify you are using the exact column names provided in the dataset context.
3. If the error is `FileNotFoundError`, strictly use the provided `DATASET_PATH` without prepending directories.
4. If the error is a security policy violation, rewrite the script without the
   blocked construct; do not try to work around the check.
5. If the error is "PermissionError: Sandbox policy", the script tried to touch
   files outside the working directory or the network: use relative paths only.
6. Only use safe libraries: pandas, numpy, matplotlib, openpyxl, pyarrow and the standard library.

{sandbox_rules}

Return ONLY the corrected, raw Python code. Do not wrap it in markdown formatting or ```python fences. Provide zero explanation.""",
        ),
        (
            "human",
            """Original subtask: {subtask}

Failing code:
{code}

Error output:
{error}

Security warnings:
{security_warnings}

Dataset context:
{dataset_context}""",
        ),
    ]
)


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()
    if lines:
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _longest_valid_python_prefix(code: str) -> tuple[str, str | None]:
    normalized = code.strip()
    if normalized.lower().startswith("python\n"):
        normalized = normalized.split("\n", 1)[1].strip()

    try:
        ast.parse(normalized)
        return normalized, None
    except SyntaxError:
        pass

    lines = normalized.splitlines()
    for index in range(len(lines) - 1, 0, -1):
        candidate = "\n".join(lines[:index]).rstrip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return (
                candidate,
                "Trimmed trailing non-code text from the generated script before execution",
            )
        except SyntaxError:
            continue

    return normalized, None


def _combine_notes(*notes: str | None) -> str | None:
    cleaned = [note for note in notes if note]
    if not cleaned:
        return None
    return " | ".join(cleaned)


COMPUTATION_MARKERS = (
    "calculate",
    "compute",
    "plot",
    "chart",
    "graph",
    "table",
    "statistics",
    "statistical",
    "numeric",
    "numerical",
    "trend",
    "benchmark",
    "data",
    "dataset",
    "csv",
    "dataframe",
    "analyze",
    "analyse",
    "analysis",
    "visualize",
    "visualise",
    "visualization",
    "average",
    "mean",
    "median",
    "mode",
    "sum",
    "total",
    "percent",
    "percentage",
    "ratio",
    "growth",
    "interest",
    "forecast",
    "regression",
    "correlation",
    "distribution",
    "count",
    "variance",
    "standard deviation",
    "probability",
    "compound",
    "histogram",
    "scatter",
    "simulate",
    "simulation",
    "aggregate",
    "group by",
    "pivot",
    "quantile",
    "percentile",
)


def _is_computational_request(text: str) -> bool:
    text_lower = text.lower()

    # If the subtask is ONLY about creation/mocking without analysis, skip it.
    # DatasetManager already handles the initial creation.
    creation_only = any(marker in text_lower for marker in ("create a dataset", "generate a dataset", "make a dataset"))
    has_analysis = has_marker(text_lower, ("plot", "calculate", "analyze", "analyse", "statistic", "trend", "chart"))

    if creation_only and not has_analysis:
        return False

    # Whole words only ("data" used to match "update" and "metadata"), and
    # common numeric asks like "average" or "compound interest" now count.
    return has_marker(text_lower, COMPUTATION_MARKERS)


def _choose_dataset_path(state: ResearchState, subtask: str) -> str | None:
    selected = state.get("selected_dataset_path")
    # A selected PDF or Word file is a RAG document, not data for pandas.
    if selected and Path(selected).exists() and Path(selected).suffix.lower() in TABULAR_EXTENSIONS:
        return str(Path(selected).resolve())

    available = [
        str(Path(path).resolve())
        for path in state.get("available_datasets", [])
        if Path(path).exists()
    ]
    return choose_dataset_for_query(f"{state.get('query', '')} {subtask}", available)


def _request_needs_dataset_analysis(text: str) -> bool:
    text_lower = text.lower()
    return any(
        marker in text_lower
        for marker in (
            "analyse",
            "analyze",
            "analysis",
            "summarize",
            "summarise",
            "statistics",
            "trend",
            "dataset",
        )
    )


def _build_dataset_context(
    state: ResearchState,
    subtask: str,
) -> tuple[str, str | None, str | None, str | None, dict | None]:
    dataset_source_path = _choose_dataset_path(state, subtask)
    available = [
        str(Path(path).resolve())
        for path in state.get("available_datasets", [])
        if Path(path).exists()
    ]

    if dataset_source_path:
        inspected = inspect_dataset_file(dataset_source_path)
        prepared_path = prepare_dataset_for_code_exec(dataset_source_path)
        schema_lines = [
            "Use this local dataset path exactly:",
            prepared_path,
            "Do not ask the user for another path and do not invent a filename.",
            f"Dataset summary: {inspected.get('summary', 'N/A')}",
        ]
        if inspected.get("row_count") is not None:
            schema_lines.append(f"Dataset rows: {inspected.get('row_count')}")
        columns = list(inspected.get("columns", []))
        if columns:
            schema_lines.append(f"Exact columns: {', '.join(columns)}")
        return (
            "\n".join(schema_lines),
            prepared_path,
            dataset_source_path,
            (
                "Prepared the dataset for sandbox execution. "
                f"Source: {dataset_source_path} | Sandbox copy: {prepared_path}"
            ),
            inspected,
        )

    if available:
        listing = "\n".join(f"- {path}" for path in available)
        return (
            "Local datasets are available, but no single best match was selected yet.\n"
            "If one clearly matches the task, use it. Otherwise keep the script runnable "
            "with a DATASET_PATH variable and a file-existence check.\n"
            f"{listing}",
            None,
            None,
            None,
            None,
        )

    return (
        "No local dataset path is available in the app context. If the task needs a dataset, "
        "write code with a DATASET_PATH variable and a clear file-existence check.",
        None,
        None,
        None,
        None,
    )


def _validate_code_security(
    code: str,
    policy: SecurityPolicy | None = None,
) -> tuple[bool, str | None, list[str], bool]:
    """Run the sandbox AST security validator against generated code.

    Uses the configured policy (CODE_SANDBOX_POLICY plus overrides); the
    standard preset was hard-coded here, so "strict" never applied to agent code.

    Returns (is_safe, block_reason_or_none, warning_messages, is_syntax_error).
    """
    result = validate_code(code, policy or _resolve_default_policy())
    warnings = [v.detail for v in result.warnings]
    if not result.is_safe:
        blocking = result.blocking_violations
        block_reason = "; ".join(v.detail for v in blocking)
        syntax_only = all(v.rule == "syntax_error" for v in blocking)
        return False, block_reason, warnings, syntax_only
    return True, None, warnings, False


def _contains_placeholder_columns(code: str) -> bool:
    code_lower = code.lower()
    placeholder_markers = (
        "column_name",
        "your_column",
        "target_column",
        "feature_column",
        "label_column",
        "replace_with",
    )
    return any(marker in code_lower for marker in placeholder_markers)


def _is_too_shallow_for_analysis(code: str) -> bool:
    code_lower = code.lower()
    load_markers = ("read_csv(", "read_excel(", "read_json(", "read_parquet(")
    analysis_markers = (
        "describe(",
        "groupby(",
        ".mean(",
        ".median(",
        ".agg(",
        "value_counts(",
        "select_dtypes(",
        ".corr(",
        "sort_values(",
        "rolling(",
        "plot(",
    )
    if not any(marker in code_lower for marker in load_markers):
        return False
    return not any(marker in code_lower for marker in analysis_markers)


def _dataset_reader_expression(dataset_path: str) -> str:
    suffix = Path(dataset_path).suffix.lower()
    if suffix == ".csv":
        return "pd.read_csv(DATASET_PATH)"
    if suffix in {".xlsx", ".xls"}:
        return "pd.read_excel(DATASET_PATH)"
    if suffix == ".json":
        return "pd.read_json(DATASET_PATH)"
    if suffix == ".parquet":
        return "pd.read_parquet(DATASET_PATH)"
    return "pd.read_csv(DATASET_PATH)"


def _build_schema_aware_analysis_script(
    dataset_path: str,
    subtask: str,
    dataset_info: dict | None,
) -> str:
    normalized_path = str(Path(dataset_path).resolve()).replace("\\", "/")
    columns = [str(column) for column in (dataset_info or {}).get("columns", [])]
    query_lower = subtask.lower()
    school_markers = ("school", "student", "attendance", "grade", "class")
    school_score_columns = [
        column
        for column in ("MathScore", "ScienceScore", "EnglishScore")
        if column in columns
    ]
    is_school_dataset = any(marker in query_lower for marker in school_markers) or bool(
        school_score_columns
    )
    reader_expression = _dataset_reader_expression(dataset_path)
    lines = [
        "import pandas as pd",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        "",
        f'DATASET_PATH = r"{normalized_path}"',
        "",
        f"df = {reader_expression}",
        "print(f'ROWS {len(df)}')",
        "print('COLUMNS', list(df.columns))",
        "print('HEAD')",
        "print(df.head().to_string(index=False))",
        "",
        "numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()",
        "print('NUMERIC_COLUMNS', numeric_columns)",
        "if numeric_columns:",
        "    print('NUMERIC_SUMMARY')",
        "    print(df[numeric_columns].describe().round(2).to_string())",
        "else:",
        "    print('NUMERIC_SUMMARY none')",
        "",
        "missing_counts = df.isna().sum()",
        "print('MISSING_VALUES')",
        "print(missing_counts.to_string())",
    ]

    if "Date" in columns:
        lines.extend(
            [
                "",
                "df['Date'] = pd.to_datetime(df['Date'], errors='coerce')",
                "dated_df = df.dropna(subset=['Date']).sort_values('Date')",
                "if not dated_df.empty and numeric_columns:",
                "    preferred_trend_columns = [col for col in ['Close', 'Revenue', 'Value'] if col in dated_df.columns]",
                "    trend_column = preferred_trend_columns[0] if preferred_trend_columns else numeric_columns[0]",
                "    start_value = float(dated_df[trend_column].iloc[0])",
                "    end_value = float(dated_df[trend_column].iloc[-1])",
                "    delta = end_value - start_value",
                "    direction = 'upward' if delta > 0 else ('downward' if delta < 0 else 'flat')",
                "    print(f'TREND {trend_column}: {direction} ({start_value:.2f} -> {end_value:.2f})')",
            ]
        )

    if is_school_dataset:
        lines.extend(
            [
                "",
                "score_columns = [col for col in ['MathScore', 'ScienceScore', 'EnglishScore'] if col in df.columns]",
                "if score_columns:",
                "    df['AverageScore'] = df[score_columns].mean(axis=1).round(2)",
                "    print('AVERAGE_SCORE_BY_STUDENT')",
                "    student_columns = [col for col in ['StudentName', 'StudentID', 'GradeLevel', 'Section', 'AverageScore'] if col in df.columns]",
                "    print(df[student_columns].sort_values('AverageScore', ascending=False).to_string(index=False))",
                "    group_column = 'GradeLevel' if 'GradeLevel' in df.columns else ('Section' if 'Section' in df.columns else None)",
                "    if group_column is not None:",
                "        print(f'AVERAGE_SCORE_BY_{group_column.upper()}')",
                "        print(df.groupby(group_column)['AverageScore'].mean().round(2).to_string())",
                "if 'AttendanceRate' in df.columns:",
                "    print('ATTENDANCE_SUMMARY')",
                "    print(df['AttendanceRate'].describe().round(2).to_string())",
            ]
        )

    lines.extend(
        [
            "",
            "print('ANALYSIS_COMPLETE')",
        ]
    )
    return "\n".join(lines)


def _inject_dataset_path(code: str, dataset_path: str | None) -> tuple[str, str | None]:
    if not dataset_path:
        return code, None

    normalized_path = str(Path(dataset_path).resolve()).replace("\\", "/")
    updated = code
    note: str | None = None

    assignment_pattern = re.compile(r"(?m)^DATASET_PATH\s*=\s*.*$")
    if assignment_pattern.search(updated):
        updated = assignment_pattern.sub(
            f'DATASET_PATH = r"{normalized_path}"',
            updated,
            count=1,
        )
        note = "Updated the generated script to use the selected dataset path"
        return updated, note

    for pattern in (
        re.compile(r"((?:\w+\.)?read_csv\(\s*)(r?['\"][^'\"]+['\"])", re.IGNORECASE),
        re.compile(r"((?:\w+\.)?read_excel\(\s*)(r?['\"][^'\"]+['\"])", re.IGNORECASE),
        re.compile(r"((?:\w+\.)?read_json\(\s*)(r?['\"][^'\"]+['\"])", re.IGNORECASE),
        re.compile(r"((?:\w+\.)?read_parquet\(\s*)(r?['\"][^'\"]+['\"])", re.IGNORECASE),
        re.compile(r"(open\(\s*)(r?['\"][^'\"]+['\"])", re.IGNORECASE),
    ):
        updated, count = pattern.subn(
            lambda match: f'{match.group(1)}r"{normalized_path}"',
            updated,
            count=1,
        )
        if count:
            note = "Rewrote the generated script to use the selected dataset path"
            return updated, note

    return updated, None


def _prepare_generated_code(raw: str, dataset_path: str | None) -> tuple[str, str | None, str | None]:
    """Strip fences and trailing prose, then point the script at the dataset."""
    code = _strip_code_fences(raw)
    code, cleanup_note = _longest_valid_python_prefix(code)
    code, dataset_note = _inject_dataset_path(code, dataset_path)
    return code, cleanup_note, dataset_note


@log_model_switches
def code_exec_node(state: ResearchState) -> dict:
    subtask = state.get("subtask", state["query"])
    subtask_id = state.get("subtask_id", subtask)
    if not _is_computational_request(subtask):
        return {
            "code_outputs": [],
            "completed_subtasks": [subtask_id],
            "agent_log": [f"CodeExec skipped for '{subtask}' because no computation was requested"],
        }

    try:
        llm = get_llm()
        policy = _resolve_default_policy()
        (
            dataset_context,
            dataset_path,
            dataset_source_path,
            dataset_context_note,
            dataset_info,
        ) = _build_dataset_context(state, subtask)
        generated = invoke_complete(
            llm,
            CODE_PROMPT.format_messages(
                subtask=subtask,
                dataset_context=dataset_context,
                sandbox_rules=SANDBOX_RULES,
            ),
        )
        code, cleanup_note, dataset_note = _prepare_generated_code(generated, dataset_path)
        if not code:
            raise ValueError("Generated code was empty")
        schema_fallback_note: str | None = None
        if dataset_path and dataset_info and (
            _contains_placeholder_columns(code)
            or (_request_needs_dataset_analysis(subtask) and _is_too_shallow_for_analysis(code))
        ):
            code = _build_schema_aware_analysis_script(dataset_path, subtask, dataset_info)
            schema_fallback_note = (
                "Replaced the model-generated script with a schema-aware analysis script "
                "based on the actual dataset"
            )

        # One loop for both failure kinds. A security block used to end the
        # subtask at once (a stray `import sys` or `exit()` lost the whole
        # analysis), and success was guessed from the output text, so any
        # output containing the word "error" was treated as a failure.
        fixes = 0
        status = "error"
        output = ""
        failure = ""
        artifacts: list[str] = []
        security_warnings: list[str] = []
        while True:
            is_safe, block_reason, security_warnings, syntax_error = _validate_code_security(code, policy)
            if is_safe:
                exec_result = execute_code(code, policy=policy, skip_validation=True)
                if exec_result.blocked and "auto-setup" in (exec_result.blocked_reason or ""):
                    raise RuntimeError(exec_result.blocked_reason)
                result = exec_result.to_dict()
                output = result["output"]
                artifacts = list(result.get("artifacts", []))
                if exec_result.success:
                    status = "success"
                    break
                status = "blocked" if exec_result.blocked else "error"
                failure = output
            else:
                status = "error" if syntax_error else "blocked"
                output = ""
                artifacts = []
                failure = (
                    f"The script is not valid Python: {block_reason}"
                    if syntax_error
                    else f"Security policy violation: {block_reason}"
                )

            if fixes >= MAX_FIX_ATTEMPTS:
                break
            fixes += 1
            try:
                fixed_raw = invoke_complete(
                    llm,
                    CODE_FIX_PROMPT.format_messages(
                        subtask=subtask,
                        code=code,
                        error=failure[-3000:],
                        security_warnings="\n".join(security_warnings) or "None",
                        dataset_context=dataset_context,
                        sandbox_rules=SANDBOX_RULES,
                    ),
                )
            except Exception:
                break  # the repair call itself failed; report the last attempt
            fixed_code, _, _ = _prepare_generated_code(fixed_raw, dataset_path)
            if not fixed_code.strip():
                break
            code = fixed_code

        security_note = (
            f"Security warnings: {'; '.join(security_warnings)}" if security_warnings else None
        )
        retry_note = f"after {fixes} fix attempt(s)" if fixes else None
        base_output = {
            "code": code,
            "dataset_path": dataset_path,
            "dataset_source_path": dataset_source_path,
            "artifacts": artifacts,
        }

        if status == "success":
            return {
                "code_outputs": [
                    {
                        **base_output,
                        "output": output,
                        "error": None,
                        "status": "success",
                        "note": _combine_notes(
                            f"Execution succeeded {retry_note}" if retry_note else "Execution succeeded",
                            security_note,
                            dataset_context_note,
                            dataset_note,
                            cleanup_note,
                            schema_fallback_note,
                        ),
                    }
                ],
                "completed_subtasks": [subtask_id],
                "agent_log": [f"CodeExec agent completed for '{subtask}'"],
            }

        if status == "blocked":
            message = f"CodeExec blocked by security policy: {failure.removeprefix('Security policy violation: ')}"
            return {
                "code_outputs": [
                    {
                        **base_output,
                        "output": output,
                        "error": message,
                        "status": "blocked",
                        "note": _combine_notes(
                            "Code blocked by sandbox security policy",
                            retry_note,
                            dataset_context_note,
                            dataset_note,
                            cleanup_note,
                            schema_fallback_note,
                        ),
                    }
                ],
                "completed_subtasks": [subtask_id],
                "error_log": [message],
                "agent_log": [f"CodeExec BLOCKED for '{subtask}': {failure[:300]}"],
            }

        return {
            "code_outputs": [
                {
                    **base_output,
                    "output": output,
                    "error": failure,
                    "status": "error",
                    "note": _combine_notes(
                        f"Execution failed {retry_note}" if retry_note else "Execution failed",
                        security_note,
                        dataset_context_note,
                        dataset_note,
                        cleanup_note,
                        schema_fallback_note,
                    ),
                }
            ],
            "completed_subtasks": [subtask_id],
            "error_log": [f"CodeExec agent runtime error: {failure[-1000:]}"],
            "agent_log": [f"CodeExec agent failed for '{subtask}'"],
        }
    except Exception as exc:
        return {
            "code_outputs": [
                {
                    "code": "",
                    "output": "",
                    "error": str(exc),
                    "status": "error",
                    "note": "Execution failed before code completed",
                    "dataset_path": None,
                    "dataset_source_path": None,
                    "artifacts": [],
                }
            ],
            "completed_subtasks": [subtask_id],
            "error_log": [f"CodeExec agent error: {exc}"],
            "agent_log": [f"CodeExec agent failed for '{subtask}'"],
        }
