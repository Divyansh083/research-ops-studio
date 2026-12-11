"""Regression tests for bugs found by end-to-end break-testing.

Each test pins one defect that was reproduced against the running app, so
that it cannot quietly come back.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.sandbox import get_policy, validate_code
from app.sandbox.models import SandboxResult


# =========================================================================
# Sandbox: static validation
# =========================================================================


@pytest.mark.parametrize(
    "code",
    [
        "import re\npattern = re.compile(r'\\d+')\nprint(pattern)",
        "import pandas as pd\ndf = pd.DataFrame({'a': [1]})\nprint(df.eval('a + 1'))",
        "import os\nprint(os.path.join('a', 'b'))",
    ],
    ids=["re.compile", "DataFrame.eval", "os.path"],
)
def test_validator_allows_methods_that_share_a_builtin_name(code):
    # `re.compile(...)` was rejected as the `compile()` builtin.
    assert validate_code(code, get_policy("standard")).is_safe


@pytest.mark.parametrize(
    "code",
    [
        "import os as o\no.system('id')",
        "import os\nq = os\nq.system('id')",
        "from os import system\nsystem('id')",
        "import os\nrun = os.system\nrun('id')",
        "from os import *\nsystem('id')",
        "_sandbox_os.system('id')",
        "e = eval\ne('1 + 1')",
        "__builtins__['eval']('1')",
        "import builtins\nbuiltins.eval('1')",
        "object.__getattribute__(object, 'mro')",
        "f = lambda: 0\nprint(f.__closure__)",
    ],
    ids=[
        "import-alias",
        "rebinding",
        "from-import",
        "reference",
        "star-import",
        "preamble-handle",
        "builtin-reference",
        "__builtins__",
        "builtins-module",
        "__getattribute__",
        "__closure__",
    ],
)
def test_validator_blocks_known_bypasses(code):
    assert not validate_code(code, get_policy("standard")).is_safe


# =========================================================================
# Sandbox: runtime guard, limits, environment
# =========================================================================


def _sandbox_available() -> bool:
    from app.sandbox.environment import sandbox_ready

    return sandbox_ready()


GUARD_PROBE = r"""
import os, json
results = {}

def attempt(name, fn):
    try:
        fn()
        results[name] = "allowed"
    except PermissionError as exc:
        results[name] = "denied" if "Sandbox policy" in str(exc) else f"other: {exc}"
    except Exception as exc:
        results[name] = f"error: {exc.__class__.__name__}"

attempt("read_project_file", lambda: open(PROJECT_FILE).read())
attempt("list_project", lambda: os.listdir(PROJECT_ROOT))
attempt("write_outside", lambda: open(OUTSIDE_FILE, "w").write("x"))
attempt("parent_environ", lambda: open(f"/proc/{os.getppid()}/environ", "rb").read())
import subprocess
attempt("subprocess", lambda: subprocess.run(["true"]))
import urllib.request
attempt("network", lambda: urllib.request.urlopen("http://127.0.0.1:9", timeout=2))
attempt("write_inside", lambda: open("inside.txt", "w").write("ok"))
results["secret_env"] = sorted(k for k in os.environ if "SECRET" in k or "API_KEY" in k)
print(json.dumps(results))
"""


@pytest.mark.skipif(not _sandbox_available(), reason="sandbox venv not provisioned")
def test_runtime_guard_blocks_escapes_and_keeps_secrets_out(tmp_path, monkeypatch):
    from app.sandbox.executor import execute_code

    project_root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("BREAKTEST_SECRET_TOKEN", "should-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "should-not-leak")
    code = (
        f"PROJECT_ROOT = {str(project_root)!r}\n"
        f"PROJECT_FILE = {str(project_root / 'README.md')!r}\n"
        f"OUTSIDE_FILE = {str(tmp_path / 'escaped.txt')!r}\n"
        + GUARD_PROBE
    )

    # skip_validation: exercise the runtime layer, not the AST checks.
    result = execute_code(code, skip_validation=True, timeout_override=60)

    assert result.success, result.stderr
    outcome = json.loads(result.stdout.splitlines()[-1])
    for name in ("read_project_file", "list_project", "write_outside", "subprocess", "network"):
        assert outcome[name] == "denied", (name, outcome[name])
    if Path("/proc").exists():
        assert outcome["parent_environ"] == "denied"
    assert outcome["write_inside"] == "allowed"
    assert outcome["secret_env"] == []
    assert not (tmp_path / "escaped.txt").exists()
    # Artifacts live in a per-run directory and are reported relative to the workspace.
    assert len(result.artifacts) == 1
    assert result.artifacts[0].startswith("runs/") and result.artifacts[0].endswith("/inside.txt")


@pytest.mark.skipif(not _sandbox_available(), reason="sandbox venv not provisioned")
def test_memory_limit_turns_huge_allocation_into_memory_error():
    from app.sandbox.executor import execute_code

    result = execute_code("x = bytearray(4 * 1024 ** 3)\nprint(len(x))", skip_validation=True)

    assert not result.success
    assert "MemoryError" in result.stderr


def test_sandbox_env_does_not_inherit_api_secrets(monkeypatch):
    from app.sandbox.environment import _build_sandbox_env

    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    env = _build_sandbox_env()

    assert "GROQ_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert env["HOME"] != str(Path.home())


def test_sandbox_settings_override_the_policy_preset(monkeypatch):
    from app.core.config import settings
    from app.sandbox.executor import _resolve_default_policy

    monkeypatch.setattr(settings, "code_sandbox_policy", "standard")
    monkeypatch.setattr(settings, "code_sandbox_timeout", 7)
    monkeypatch.setattr(settings, "code_sandbox_allow_network", True)
    monkeypatch.setattr(settings, "code_sandbox_max_memory_mb", None)

    policy = _resolve_default_policy()

    assert policy.max_execution_time_seconds == 7
    assert policy.allow_network is True
    assert policy.max_memory_mb == get_policy("standard").max_memory_mb
    # The shared preset object is not mutated.
    assert get_policy("standard").max_execution_time_seconds != 7


def test_executor_caps_captured_output(tmp_path):
    from app.sandbox.executor import execute_code

    def flood(cmd, **kwargs):
        kwargs["stdout"].write(b"y" * 3_000_000)
        return MagicMock(returncode=0)

    with patch("app.sandbox.executor.sandbox_ready", return_value=True), patch(
        "app.sandbox.executor.get_sandbox_workspace", return_value=tmp_path
    ), patch("app.sandbox.executor.get_sandbox_root", return_value=tmp_path), patch(
        "app.sandbox.executor.get_sandbox_python", return_value=tmp_path / "python"
    ), patch("app.sandbox.executor._build_sandbox_env", return_value={}), patch(
        "app.sandbox.executor.subprocess.run", side_effect=flood
    ):
        result = execute_code("print('y' * 10)", policy="standard")

    assert len(result.stdout) < get_policy("standard").max_output_bytes + 100
    assert result.stdout.endswith("[output truncated]")


# =========================================================================
# Datasets and API
# =========================================================================


def test_inspect_dataset_handles_cp1252_csv_and_strips_bom(tmp_path):
    from app.tools.dataset_registry import inspect_dataset_file

    cp1252 = tmp_path / "excel_export.csv"
    cp1252.write_bytes("Name,City\nJosé,Zürich\n".encode("cp1252"))
    bom = tmp_path / "bom.csv"
    bom.write_bytes("\ufeffDate,Close\n2026-01-01,1\n".encode("utf-8"))

    assert inspect_dataset_file(str(cp1252))["columns"] == ["Name", "City"]
    assert inspect_dataset_file(str(bom))["columns"] == ["Date", "Close"]


def test_uploaded_csv_is_stored_as_utf8(tmp_path):
    from app.tools.dataset_registry import save_uploaded_dataset

    with patch("app.tools.dataset_registry.get_dataset_upload_dir", return_value=tmp_path):
        saved = save_uploaded_dataset("export.csv", "Name\nJosé\n".encode("cp1252"))

    assert Path(saved).read_text(encoding="utf-8") == "Name\nJosé\n"


def test_selected_dataset_path_must_stay_inside_dataset_root(tmp_path):
    from app.services.dataset_service import DatasetPathError, resolve_selected_dataset_path

    root = tmp_path / "data"
    root.mkdir()
    (root / "ok.csv").write_text("a\n1\n", encoding="utf-8")
    (root / "folder").mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("x", encoding="utf-8")

    with patch("app.services.dataset_service.get_dataset_root", return_value=root):
        assert resolve_selected_dataset_path(str(root / "ok.csv")) == str(root / "ok.csv")
        assert resolve_selected_dataset_path(str(root / "gone.csv")) is None
        assert resolve_selected_dataset_path("   ") is None
        with pytest.raises(DatasetPathError):
            resolve_selected_dataset_path(str(secret))
        with pytest.raises(DatasetPathError):
            resolve_selected_dataset_path(str(root / ".." / "secret.txt"))
        with pytest.raises(DatasetPathError):
            resolve_selected_dataset_path(str(root / "folder"))


@pytest.fixture()
def client():
    from app.main import app

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("query", ["   ", "\n\t", "x" * 5000])
def test_research_rejects_blank_or_oversized_queries(client, query):
    response = client.post("/api/research/stream", json={"query": query})
    assert response.status_code == 422


def test_research_rejects_dataset_outside_data_folder(client):
    response = client.post(
        "/api/research/stream",
        json={"query": "analyze it", "selected_dataset_path": "/etc/hostname"},
    )
    assert response.status_code == 400
    assert "dataset folder" in response.json()["detail"]


def test_oversized_upload_gets_413_not_422(client):
    payload = base64.b64encode(b"a" * (10 * 1024 * 1024 + 1)).decode()
    response = client.post(
        "/api/datasets/upload", json={"filename": "big.csv", "content_base64": payload}
    )
    assert response.status_code == 413


def test_preview_of_csv_with_empty_cells_is_valid_json(client, tmp_path):
    csv_path = tmp_path / "blanks.csv"
    csv_path.write_text("a,b\n1,\n,2.5\n", encoding="utf-8")

    with patch(
        "app.api.routers.datasets.discover_local_datasets", return_value=[str(csv_path.resolve())]
    ):
        response = client.get("/api/datasets/preview", params={"path": str(csv_path)})

    assert response.status_code == 200
    assert response.json()["data"] == [{"a": 1.0, "b": None}, {"a": None, "b": 2.5}]


def test_server_errors_keep_cors_headers():
    from app.main import create_app

    app = create_app()

    @app.get("/boom")
    async def boom():
        raise RuntimeError("kaput")

    response = TestClient(app, raise_server_exceptions=False).get(
        "/boom", headers={"Origin": "http://localhost:3000"}
    )
    assert response.status_code == 500
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "kaput" in response.json()["detail"]


@pytest.mark.asyncio
async def test_stream_stops_when_client_disconnects():
    from app.api.routers import research as research_router
    from app.schemas.research import ResearchRunRequest

    produced: list[int] = []

    async def fake_astream(state, stream_mode):
        for index in range(5):
            produced.append(index)
            yield {f"node_{index}": {"agent_log": [f"step {index}"]}}

    checks = {"count": 0}

    async def is_disconnected():
        checks["count"] += 1
        return checks["count"] > 1  # the browser goes away after the first event

    request = MagicMock()
    request.is_disconnected = is_disconnected
    with patch.object(research_router.research_graph, "astream", fake_astream), patch(
        "app.api.routers.research.discover_local_datasets", return_value=[]
    ):
        response = await research_router.stream_research(ResearchRunRequest(query="q"), request)
        lines = [line async for line in response.body_iterator]

    types = [json.loads(line)["type"] for line in lines]
    assert types == ["start", "update"]
    assert len(produced) == 2  # the graph stream was closed, not drained


# =========================================================================
# LLM output handling and the quality loop
# =========================================================================


def test_invoke_complete_continues_after_length_cutoff():
    from app.graph.llm import invoke_complete

    first = AIMessage(content="Part one, ", response_metadata={"finish_reason": "length"})
    second = AIMessage(content="part two.", response_metadata={"finish_reason": "stop"})
    llm = MagicMock()
    llm.invoke.side_effect = [first, second]

    assert invoke_complete(llm, []) == "Part one, part two."
    assert llm.invoke.call_count == 2


def _verdict(score, passed=False):
    from app.graph.quality_gate import QualityVerdict

    return QualityVerdict(passed=passed, score=score, feedback="needs work")


def test_quality_loop_keeps_best_attempt_and_regenerates_from_evidence():
    from app.graph.quality_loop import quality_loop

    outputs = iter(["draft-1", "draft-2", "draft-3"])
    feedback_seen: list[str] = []

    def regenerate(feedback: str) -> str:
        feedback_seen.append(feedback)
        return next(outputs)

    with patch(
        "app.graph.quality_loop.evaluate_quality",
        side_effect=[_verdict(3.25), _verdict(1.0), _verdict(2.75)],
    ):
        result = quality_loop(
            generate_fn=lambda: "draft-0",
            query="q",
            max_retries=2,
            min_score=4.0,
            regenerate_fn=regenerate,
        )

    assert result.passed is False
    assert result.output == "draft-0"  # 3.25 beats the later 1.0 and 2.75
    assert result.final_score == 3.25
    assert len(feedback_seen) == 2 and "needs work" in feedback_seen[0]


def test_quality_loop_passes_its_min_score_to_the_evaluator():
    from app.graph.quality_loop import quality_loop

    with patch(
        "app.graph.quality_loop.evaluate_quality", return_value=_verdict(4.0, passed=True)
    ) as evaluate:
        quality_loop(generate_fn=lambda: "x", query="q", min_score=2.5)

    assert evaluate.call_args.kwargs["min_score"] == 2.5


def test_evaluator_sees_the_end_of_long_outputs():
    from app.graph.quality_gate import _excerpt_for_evaluation

    report = "start " + ("body " * 5000) + "THE-END"
    excerpt = _excerpt_for_evaluation(report)

    assert excerpt.startswith("start")
    assert excerpt.endswith("THE-END")
    assert "omitted" in excerpt


def test_duplicate_evidence_is_dropped():
    from app.graph.evidence import unique_rag_results, unique_search_results

    search = [
        {"url": "https://a.com/x/", "title": "A"},
        {"url": "https://A.com/x#top", "title": "A again"},
        {"url": "https://b.com", "title": "B"},
    ]
    rag = [
        {"source": "doc.pdf", "content": "same  text"},
        {"source": "doc.pdf", "content": "same text"},
        {"source": "doc.pdf", "content": "other"},
    ]

    assert [r["title"] for r in unique_search_results(search)] == ["A", "B"]
    assert len(unique_rag_results(rag)) == 2


# =========================================================================
# Routing and dataset selection
# =========================================================================


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Analyze the generated dataset", False),
        ("Create a comparison table of LangGraph vs CrewAI features", False),
        ("How to create a dataset for machine learning?", False),
        ("Create a table with 20 rows of sample sales data", True),
        ("Create a dataset of 25 students with attendance and scores", True),
    ],
)
def test_dataset_creation_detection_uses_whole_words(query, expected):
    from app.graph.agents.dataset_manager import _is_dataset_creation_request

    assert _is_dataset_creation_request(query.lower()) is expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("What is the long-run price trend of Bitcoin?", False),
        ("Show the stock price trend for Apple in 2024", False),
        ("Write code to analyze the stock price dataset", True),
        ("Run code on the attendance dataset", True),
    ],
)
def test_dataset_manager_routing(query, expected):
    from app.graph.agents.dataset_manager import query_requires_dataset_manager

    assert query_requires_dataset_manager({"query": query}) is expected


def test_creation_request_does_not_reuse_a_loosely_matching_dataset(tmp_path):
    from app.graph.agents import dataset_manager

    old_dataset = tmp_path / "Create_School_Analyze.csv"
    old_dataset.write_text("StudentID,AttendanceRate\nS1,90\n", encoding="utf-8")
    state = {
        "query": "Create a dataset of 25 students with attendance and scores",
        "available_datasets": [str(old_dataset)],
    }
    generated = {
        "status": "success",
        "data": [{"StudentID": "S9", "Score": 80}],
        "rows": 1,
        "columns": ["StudentID", "Score"],
    }

    with patch.object(dataset_manager, "get_llm"), patch.object(
        dataset_manager, "dataset_pipeline", return_value=generated
    ), patch.object(dataset_manager, "find_generated_dataset", return_value=None), patch.object(
        dataset_manager,
        "save_generated_dataset",
        return_value={"path": str(tmp_path / "new.csv"), "columns": ["StudentID", "Score"], "row_count": 1},
    ) as save:
        result = dataset_manager.dataset_manager_node(state)

    assert result["dataset_outputs"][0]["status"] == "created"
    assert save.called


def test_saving_new_dataset_is_not_replaced_by_a_fuzzy_match(tmp_path):
    from app.tools import dataset_registry

    with patch.object(dataset_registry, "get_generated_dataset_dir", return_value=tmp_path), patch.object(
        dataset_registry, "get_generated_dataset_manifest_path", return_value=tmp_path / "manifest.json"
    ):
        first = dataset_registry.save_generated_dataset(
            "school.csv", "a\n1\n", "school attendance data", "School data", ["a"], 1
        )
        second = dataset_registry.save_generated_dataset(
            "school.csv", "b\n2\n", "school scores by subject", "School scores", ["b"], 1
        )
        again = dataset_registry.save_generated_dataset(
            "school.csv", "c\n3\n", "school attendance data", "School data", ["c"], 1
        )

    assert first["path"] != second["path"]
    assert Path(second["path"]).read_text(encoding="utf-8") == "b\n2\n"
    assert again["path"] == first["path"]  # identical request: reuse


def test_domain_inference_and_filenames_ignore_partial_words():
    from app.tools.dataset_registry import generate_dataset_filename, infer_dataset_domain

    assert infer_dataset_domain("three ways to grow a community with velocity") is None
    assert generate_dataset_filename("Create a school dataset and analyze attendance") == (
        "School_Attendance.csv"
    )


def test_dataset_selection_ignores_documents(tmp_path):
    from app.tools.dataset_registry import choose_dataset_for_query

    pdf = tmp_path / "stock_report.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    assert choose_dataset_for_query("analyze the stock data", [str(pdf)]) is None


def test_supervisor_keeps_llm_subtasks_when_forcing_one_in():
    from app.graph.agents import supervisor

    planned = [{"agent": "rag", "subtask": f"angle {index}"} for index in range(4)]
    response = AIMessage(content=json.dumps(planned))
    with patch.object(supervisor, "get_llm") as get_llm, patch.object(
        supervisor, "_should_force_web_search", return_value=True
    ):
        get_llm.return_value.invoke.return_value = response
        result = supervisor.supervisor_node({"query": "compare frameworks", "dataset_outputs": []})

    subtasks = [task["subtask"] for task in result["subtasks"]]
    assert all(f"angle {index}" in subtasks for index in range(4))


# =========================================================================
# Code execution agent
# =========================================================================


def _code_state(subtask: str) -> dict:
    return {
        "query": subtask,
        "subtask": subtask,
        "dataset_outputs": [],
        "code_outputs": [],
        "available_datasets": [],
    }


def test_code_exec_repairs_blocked_code_instead_of_giving_up():
    from app.graph.agents import code_exec

    blocked = AIMessage(content="import sys\nprint(sum([1, 2]))\nsys.exit(0)")
    fixed = AIMessage(content="print(sum([1, 2]))")
    with patch.object(code_exec, "get_llm") as get_llm, patch.object(
        code_exec, "execute_code", return_value=SandboxResult(stdout="3", return_code=0)
    ) as execute:
        get_llm.return_value.invoke.side_effect = [blocked, fixed]
        result = code_exec.code_exec_node(_code_state("Calculate the total of the numbers"))

    output = result["code_outputs"][0]
    assert output["status"] == "success"
    assert "sys" not in execute.call_args.args[0]


def test_code_exec_success_comes_from_exit_code_not_output_text():
    from app.graph.agents import code_exec

    with patch.object(code_exec, "get_llm") as get_llm, patch.object(
        code_exec,
        "execute_code",
        return_value=SandboxResult(stdout="Mean squared error: 0.31", return_code=0),
    ):
        get_llm.return_value.invoke.return_value = AIMessage(content="print('Mean squared error: 0.31')")
        result = code_exec.code_exec_node(_code_state("Calculate the regression error"))

    assert result["code_outputs"][0]["status"] == "success"
    assert get_llm.return_value.invoke.call_count == 1  # no needless "fix" round


def test_code_exec_validates_with_the_configured_policy(monkeypatch):
    from app.core.config import settings
    from app.graph.agents import code_exec

    monkeypatch.setattr(settings, "code_sandbox_policy", "strict")
    # "sqlite3" is allowed by the standard preset but not on strict's whitelist.
    code = AIMessage(content="import sqlite3\nprint(1)")
    with patch.object(code_exec, "get_llm") as get_llm, patch.object(code_exec, "execute_code") as execute:
        get_llm.return_value.invoke.return_value = code
        result = code_exec.code_exec_node(_code_state("Calculate the average"))

    assert result["code_outputs"][0]["status"] == "blocked"
    execute.assert_not_called()


@pytest.mark.parametrize(
    ("subtask", "expected"),
    [
        ("Compute compound interest on 1000 at 5% for 10 years", True),
        ("Find the average and median salary", True),
        ("Explain the difference between RAG and fine-tuning", False),
        ("Explain how metadata updates work", False),
    ],
)
def test_computational_request_detection(subtask, expected):
    from app.graph.agents.code_exec import _is_computational_request

    assert _is_computational_request(subtask) is expected


# =========================================================================
# Ingestion
# =========================================================================


def test_ingest_chunk_ids_are_stable(tmp_path):
    from app.ingestion.ingest import _chunk_id

    doc = tmp_path / "a.txt"
    assert _chunk_id(doc, 0, "text") == _chunk_id(doc, 0, "text")
    assert _chunk_id(doc, 0, "text") != _chunk_id(doc, 1, "text")


def test_one_shared_word_does_not_pick_a_dataset(tmp_path):
    from app.tools.dataset_registry import choose_dataset_for_query

    stock = tmp_path / "stock_prices.csv"
    stock.write_text("Date,Open,Close,Volume\n2026-01-01,1,2,3\n", encoding="utf-8")

    # "prices" alone made a GPU-price question analyse the stock file.
    assert choose_dataset_for_query("Run a quick comparison of cloud GPU prices", [str(stock)]) is None
    assert choose_dataset_for_query("analyze the stock data", [str(stock)]) == str(stock.resolve())


def test_uploaded_document_is_indexed_and_not_selected_as_dataset(client, tmp_path):
    with patch("app.tools.dataset_registry.get_dataset_upload_dir", return_value=tmp_path), patch(
        "app.api.routers.datasets.ingest_file", return_value=3
    ) as ingest, patch("app.api.routers.datasets.list_datasets", return_value=[]):
        response = client.post(
            "/api/datasets/upload",
            json={"filename": "notes.pdf", "content_base64": base64.b64encode(b"%PDF-1.4 x").decode()},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["rag_chunks"] == 3
    assert body["selected_dataset_path"] is None
    ingest.assert_called_once()


def test_docx_is_loaded_without_unstructured(tmp_path):
    import docx

    from app.ingestion.ingest import _load_file

    path = tmp_path / "memo.docx"
    document = docx.Document()
    document.add_paragraph("Quarterly memo body")
    document.save(path)

    with patch("app.ingestion.ingest.UnstructuredWordDocumentLoader") as unstructured:
        docs = _load_file(path)

    assert docs[0].page_content == "Quarterly memo body"
    unstructured.assert_not_called()


def test_code_exec_ignores_a_selected_document(tmp_path):
    from app.graph.agents.code_exec import _choose_dataset_path

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    state = {"query": "calculate totals", "selected_dataset_path": str(pdf), "available_datasets": [str(pdf)]}
    assert _choose_dataset_path(state, "calculate totals") is None


# --- Groq 413 "Request too large": prompt + reply allowance over the TPM limit ---

def test_reply_budget_keeps_request_under_limit():
    from unittest.mock import MagicMock, patch
    from langchain_core.messages import HumanMessage
    from app.graph import llm as llm_mod

    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="ok", response_metadata={"finish_reason": "stop"})
    msgs = [HumanMessage(content="x" * 14000)]  # about 4000 tokens
    with patch.object(llm_mod.settings, "llm_request_token_limit", 8000), \
         patch.object(llm_mod.settings, "llm_max_tokens", 8192):
        llm_mod.invoke_complete(llm, msgs)
        sent = llm.invoke.call_args.kwargs["max_tokens"]
        assert llm_mod.estimate_tokens(msgs) + sent <= 8000


def test_prompt_with_no_room_is_shortened_to_fit():
    from unittest.mock import MagicMock, patch
    from langchain_core.messages import HumanMessage
    from app.graph import llm as llm_mod

    llm = MagicMock()
    with patch.object(llm_mod.settings, "llm_request_token_limit", 8000):
        llm_mod.invoke_bounded(llm, [HumanMessage(content="TASK " + "x" * 40000 + " LAST ERROR")])
    sent = llm.invoke.call_args.args[0]
    assert sent[0].content.startswith("TASK ") and sent[0].content.endswith(" LAST ERROR")
    assert llm_mod.estimate_tokens(sent) + llm.invoke.call_args.kwargs["max_tokens"] <= 8000


def test_fit_sections_trims_longest_and_keeps_short():
    from app.graph.evidence import fit_sections

    out = fit_sections({"summary": "s" * 30000, "search": "w" * 2000, "errors": "none"}, 10000)
    assert out["errors"] == "none" and out["search"] == "w" * 2000
    assert sum(len(v) for v in out.values()) <= 10000


def test_synthesiser_prompt_fits_request_limit():
    from unittest.mock import MagicMock, patch
    from app.graph.agents import synthesiser
    from app.graph import llm as llm_mod

    fake = MagicMock()
    fake.invoke.return_value = MagicMock(content="## Executive Summary\nok", response_metadata={"finish_reason": "stop"})
    state = {
        "query": "Compare RAG and fine-tuning",
        "summaries": ["long summary " * 3000],
        "search_results": [{"title": f"t{i}", "url": f"https://e.com/{i}", "snippet": "s" * 300} for i in range(10)],
        "rag_results": [], "dataset_outputs": [], "code_outputs": [], "error_log": [],
    }
    with patch.object(synthesiser, "get_llm", return_value=fake), \
         patch.object(llm_mod.settings, "llm_request_token_limit", 8000), \
         patch.object(synthesiser, "quality_loop", side_effect=lambda generate_fn, **k: MagicMock(output=generate_fn(), history=[], passed=True, final_score=5)):
        synthesiser.synthesiser_node(state)
    msgs = fake.invoke.call_args.args[0]
    assert llm_mod.estimate_tokens(msgs) + fake.invoke.call_args.kwargs["max_tokens"] <= 8000


# --- Web search returned redirect paths ("/go/v1/...") instead of page addresses ---

def _search_with(per_backend):
    from unittest.mock import MagicMock, patch
    from app.tools import search_tool

    def text(query, *, backend, **_):
        answer = per_backend.get(backend, [])
        if isinstance(answer, Exception):
            raise answer
        return answer

    client = MagicMock()
    client.return_value.__enter__.return_value.text.side_effect = text
    with patch.object(search_tool, "SEARCH_CLIENT", client), patch.object(search_tool.time, "sleep"), \
         patch.object(search_tool, "SEARCH_BACKENDS", ("first", "auto")):
        return search_tool.duckduckgo_search("rag")


REDIRECT = {"title": "t", "body": "snippet", "href": "/go/v1/Adea3bEg0kk"}
REAL = {"title": "IBM", "body": "snippet", "href": "https://www.ibm.com/think/topics/rag"}


def test_search_moves_on_when_an_engine_returns_redirect_paths():
    assert [r["url"] for r in _search_with({"first": [REDIRECT], "auto": [REAL]})] == [REAL["href"]]


def test_search_survives_one_engine_failing():
    assert _search_with({"first": RuntimeError("down"), "auto": [REAL]})[0]["title"] == "IBM"


def test_search_never_returns_a_dead_link():
    results = _search_with({"first": [REDIRECT], "auto": [REDIRECT]})
    assert results == [{"title": "t", "snippet": "snippet", "url": ""}]


def test_search_reports_an_error_when_every_engine_fails():
    down = RuntimeError("no network")
    assert _search_with({"first": down, "auto": down})[0]["title"] == "Search error"


def test_report_prompt_has_no_empty_links():
    from app.graph.agents.synthesiser import _source_label

    assert _source_label({"title": "t", "url": ""}) == "t (link not available)"
    assert _source_label({"title": "t", "url": "https://a.com"}) == "[t](https://a.com)"


def test_search_retries_once_when_engines_come_back_empty():
    from unittest.mock import patch
    from app.tools import search_tool

    hit = [{"title": "IBM", "snippet": "s", "url": "https://www.ibm.com"}]
    with patch.object(search_tool, "_search_once", side_effect=[[], hit]), \
         patch.object(search_tool.time, "sleep"):
        assert search_tool.duckduckgo_search("rag") == hit


def test_dataset_prompts_honour_the_requested_size():
    from unittest.mock import MagicMock
    from langchain_core.messages import AIMessage
    from app.graph.agents import dataset_manager

    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="[]")
    dataset_manager.generate_dataset_raw(llm, "40 employees")
    dataset_manager.fix_dataset_raw(llm, [], "empty", "40 employees")
    for call in llm.invoke.call_args_list:
        assert "exactly what the request asks for" in call.args[0][0].content


@pytest.mark.parametrize(
    "raw, shown",
    [
        (r"\(10{,}000 \times 1.07 = 10{,}700\)", "10,000 × 1.07 = 10,700"),
        (r"\[ A = \frac{P}{n} \approx 5 \]", " A = (P) / (n) ≈ 5 "),
        (r"cost \$5 and C:\temp\tools", r"cost \$5 and C:\temp\tools"),
        ("`\\times` and ```\n\\frac{a}{b}\n```", "`\\times` and ```\n\\frac{a}{b}\n```"),
        ("- [RAG](https://a.com/x_(y)) **bold**", "- [RAG](https://a.com/x_(y)) **bold**"),
    ],
)
def test_latex_is_readable_in_the_report(raw, shown):
    from app.graph.text_match import plain_math

    assert plain_math(raw) == shown
