# Multi-Agent Research Assistant

Research workspace built with LangGraph, Groq, ChromaDB, a FastAPI backend, and a Next.js frontend.

## What It Does

- Plans research tasks with a LangGraph supervisor
- Uses web search, local RAG, dataset generation, and code execution agents
- Runs generated Python inside a dedicated sandbox under `.code_sandbox/`
- Lets users generate or upload datasets and analyze them from the UI
- Streams research progress live to the frontend

## Stack

- Frontend: Next.js
- Backend: FastAPI
- Orchestration: LangGraph
- LLM: Groq
- Embeddings: HuggingFace sentence transformers
- Vector store: ChromaDB
- Search: `ddgs` (Yahoo, Startpage, Mojeek, DuckDuckGo, then any other engine it supports)

## Project Layout

```text
app/         FastAPI app, LangGraph flow, tools, sandbox, ingestion
frontend/    Next.js frontend
data/        Sample, uploaded, generated, and test datasets/docs
scripts/     Project launch and setup helpers
tests/       Automated test suite
run.cmd      Windows launcher for backend + frontend
```

## Prerequisites

- Python 3.10+
- Node.js 18+
- A valid Groq API key

## Environment

Copy the environment files:

```bash
cp .env.example .env
cp frontend/.env.local.example frontend/.env.local
```

Set at least:

- `GROQ_API_KEY`
- `LLM_MODEL`

Default examples in [.env.example](.env.example):

- `GROQ_API_KEY=your_groq_api_key_here`
- `LLM_MODEL=openai/gpt-oss-120b` (Groq retired `llama-3.3-70b-versatile`)
- `LLM_FALLBACK_MODELS=qwen/qwen3.8-27b,openai/gpt-oss-20b` (see [Model fallback](#model-fallback))
- `LLM_MAX_TOKENS=8192` (replies cut off at this limit are continued automatically)
- `LLM_REQUEST_TOKEN_LIMIT=8000` (Groq's free tier refuses larger requests; `0` on a tier without that limit)
- `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5`

## Setup

Render note:
- If you deploy on Render, pin Python with `PYTHON_VERSION=3.11.11` in the service environment or by keeping the repo-root `.python-version` file.

### 1. Install dependencies

```bash
pip install -r requirements.txt
cd frontend
npm install
cd ..
```

### 2. Initialize the code sandbox

```bash
python -m app.sandbox.environment --setup-sandbox
```

### 3. Ingest the sample docs

```bash
python -m app.ingestion.ingest --path ./data/sample_docs
```

## Running the App

### Windows launcher

```powershell
.\run.cmd
```

Optional clean start:

```powershell
.\run.cmd clean
```

To stop only services started by the launcher:

```powershell
.\scripts\stop_all.cmd
```

`stop_all.cmd` only stops launcher-managed processes. The launcher never kills other apps: if port `8000` or `3000` is taken it exits with a message. Set `API_PORT` to use another API port, and `API_HOST=0.0.0.0` only if you really want the API reachable from your network (it executes generated code).

### Manual start

Terminal 1:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2:

```bash
cd frontend
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

## Model fallback

Groq limits tokens and requests per minute and per day, separately for each model. When `LLM_MODEL` runs out, at the start of a run or halfway through, the current step continues on the next model in `LLM_FALLBACK_MODELS`:

- A model that hit a limit is skipped for as long as Groq says, then used again.
- The same happens when a model is retired, overloaded or unreachable.
- "Request too large" (HTTP 413) goes to the next model; if every model refuses, the prompt is shortened and sent again.
- If all models are at their limit, the run waits up to `LLM_FALLBACK_MAX_WAIT` seconds. After that it reports which limits were hit and when to try again, and returns the research summary if there is one.

Each switch is written to the agent log, for example `LLM switched to qwen/qwen3.8-27b (openai/gpt-oss-120b: tokens-per-minute limit reached)`. To see which models your key can use: `curl https://api.groq.com/openai/v1/models -H "Authorization: Bearer $GROQ_API_KEY"`.

## Dataset Flow

- Local datasets under `data/` are auto-discovered
- Uploaded datasets are stored under `data/uploads/` (max 10 MB). CSV uploads are re-encoded to UTF-8, so Excel exports in Windows-1252 work.
- Uploaded `.pdf` and `.docx` files are indexed for document search (RAG) right away; they are not used as tabular datasets.
- Agent-generated datasets are stored under `data/generated/`. A request to create a dataset always creates one, except when the exact same request was made before. If no model can generate it, the request fails with the reason; only stock and school requests have built-in placeholder data, which is labelled as such.
- `selected_dataset_path` must point to a file inside `DATASET_ROOT_DIR` (`./data`); anything else is refused with HTTP 400.
- The selected dataset is copied into the sandbox workspace before code execution

Example requests:

1. `Create a school dataset and then write and execute a Python script to analyze it.`
2. `Write and execute a Python script to analyze the available stock price dataset and explain the trend.`
3. `What are the key differences between RAG and fine-tuning for LLM customisation?`

## Code Sandbox

Generated Python is executed in the dedicated local sandbox, not in the main project interpreter.

Setup command:

```bash
python -m app.sandbox.environment --setup-sandbox
```

The sandbox is used for:

- Python package isolation
- local dataset staging
- code execution policy enforcement
- artifact generation

How generated code is contained:

- **Static checks** reject blocked imports and calls before anything runs, including aliases (`import os as o; o.system`), `from os import system`, references such as `run = os.system`, and dunder escapes such as `__builtins__` or `__getattribute__`.
- **Runtime guard**: a Python audit hook in the injected preamble denies starting processes, network access, `ctypes`, writes outside `.code_sandbox/workspace/`, and reads of the project folder, your home folder and other processes' `/proc` entries.
- **Limits**: memory (`RLIMIT_AS`), file size and CPU time are capped; output is read back capped at 1 MB.
- **Environment**: the script gets a minimal environment, so API keys and other secrets of the server process are not visible to it.
- Each run executes in its own folder, `.code_sandbox/workspace/runs/<id>/`; its files are the run's artifacts. The newest 100 runs are kept (`CODE_SANDBOX_KEEP_RUNS`).

`CODE_SANDBOX_POLICY` picks a preset (`strict`, `standard`, `permissive`). `CODE_SANDBOX_TIMEOUT`, `CODE_SANDBOX_MAX_MEMORY_MB`, `CODE_SANDBOX_MAX_OUTPUT_BYTES`, `CODE_SANDBOX_MAX_FILES`, `CODE_SANDBOX_ALLOW_NETWORK` and `CODE_SANDBOX_AUDIT_LOG` override that preset when set and are ignored when left empty.

When generated code is blocked or fails, the agent sends the error back to the LLM for a fix, up to two times.

## Documents and RAG

Place `.pdf`, `.docx` or `.txt` documents in `data/sample_docs/` and ingest them with the commands below (documents uploaded from the UI are indexed automatically). Ingesting again without `--reset` updates chunks in place instead of duplicating them.

```bash
python -m app.ingestion.ingest --path ./data/sample_docs
python -m app.ingestion.ingest --path ./data/sample_docs --reset
```

## Testing

Run the full test suite:

```bash
python -m pytest tests -q
```

## Docker

```bash
docker compose up --build
```

Make sure your `.env` contains a valid `GROQ_API_KEY` before starting Docker.

This starts:

- API on `http://localhost:8000`
- frontend on `http://localhost:3000`

## Helpful Files

- [run.cmd](run.cmd)
- [scripts/run_all.py](scripts/run_all.py)
- [scripts/stop_all.cmd](scripts/stop_all.cmd)
- [app/main.py](app/main.py)
- [app/core/config.py](app/core/config.py)
- [app/graph/llm.py](app/graph/llm.py)
- [app/graph/model_fallback.py](app/graph/model_fallback.py)
- [app/sandbox/environment.py](app/sandbox/environment.py)
- [frontend/app/page.tsx](frontend/app/page.tsx)

## Notes

- `chroma_db/` is created on first ingestion
- LangSmith tracing is optional and controlled via `.env`
- If PowerShell blocks `npm`, use `npm.cmd`
