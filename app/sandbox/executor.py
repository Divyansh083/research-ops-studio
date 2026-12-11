"""
Sandbox Execution Engine — the main entry point for running code safely.

Orchestrates the full pipeline:
    Sanitise → Validate → Preamble → Execute → Collect output

This replaces the old ``run_python()`` as the primary executor while the
old function is kept as a thin wrapper for backward compatibility.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import IO, Any

from app.sandbox.models import SandboxResult, ValidationResult
from app.sandbox.policy import STANDARD_POLICY, SecurityPolicy, get_policy
from app.sandbox.sanitizer import inject_safe_preamble, sanitize_code
from app.sandbox.validators import validate_code

from app.sandbox.environment import (
    _build_sandbox_env,
    get_sandbox_python,
    get_sandbox_workspace,
    sandbox_ready,
    setup_sandbox,
    get_sandbox_root,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def execute_code(
    code: str,
    *,
    policy: SecurityPolicy | str | None = None,
    inputs: dict[str, Any] | None = None,
    timeout_override: int | None = None,
    skip_validation: bool = False,
) -> SandboxResult:
    """
    Execute Python *code* inside the sandbox with full security pipeline.

    Parameters
    ----------
    code : str
        Raw Python source (may include markdown fences).
    policy : SecurityPolicy | str | None
        Security policy to apply. Accepts a ``SecurityPolicy`` instance,
        a policy level name (``"strict"``, ``"standard"``, ``"permissive"``),
        or ``None`` for the default (``STANDARD_POLICY``).
    inputs : dict | None
        Optional name→value mapping injected as environment variables
        prefixed with ``SANDBOX_INPUT_`` into the subprocess.
    timeout_override : int | None
        Override the policy's max execution time (seconds).
    skip_validation : bool
        If *True*, skip AST validation (use only when code is trusted,
        e.g. schema-aware analysis scripts built by the system itself).

    Returns
    -------
    SandboxResult
    """
    # ── Resolve policy ──────────────────────────────────────────────────
    if policy is None:
        resolved_policy = _resolve_default_policy()
    elif isinstance(policy, str):
        resolved_policy = _apply_settings_overrides(get_policy(policy))
    else:
        resolved_policy = policy

    timeout = timeout_override or resolved_policy.max_execution_time_seconds

    # ── Layer 1: Sanitise code ──────────────────────────────────────────
    clean_code, sanitize_warnings = sanitize_code(
        code, max_length=resolved_policy.max_code_length,
    )

    if not clean_code.strip():
        return SandboxResult(
            blocked=True,
            blocked_reason="Submitted code is empty after sanitisation",
            validation=ValidationResult(),
        )

    # ── Layer 2: AST Security Validation ────────────────────────────────
    if skip_validation:
        validation = ValidationResult()
    else:
        validation = validate_code(clean_code, resolved_policy)

    if not validation.is_safe:
        block_details = "; ".join(v.detail for v in validation.blocking_violations)
        logger.warning("Sandbox BLOCKED code execution: %s", block_details)
        if resolved_policy.audit_log:
            _audit_log("BLOCKED", clean_code, block_details)
        return SandboxResult(
            blocked=True,
            blocked_reason=f"Security policy violation: {block_details}",
            validation=validation,
        )

    # Log warnings (but continue)
    for w in validation.warnings:
        logger.info("Sandbox validation warning: %s", w.detail)

    # ── Layer 3: Inject safe preamble ───────────────────────────────────
    final_code = inject_safe_preamble(clean_code)

    # Windows: matplotlib can crash during interpreter teardown, so exit hard
    # there after flushing. Elsewhere exit normally so files the script left
    # open are flushed and closed.
    final_code += (
        "\nimport os as _sandbox_exit_os\n"
        "if _sandbox_exit_os.name == 'nt':\n"
        "    import sys as _sandbox_exit_sys\n"
        "    _sandbox_exit_sys.stdout.flush()\n"
        "    _sandbox_exit_sys.stderr.flush()\n"
        "    _sandbox_exit_os._exit(0)\n"
    )

    # ── Layer 4: Process Isolation — execute in sandbox subprocess ──────
    if not sandbox_ready():
        try:
            setup_sandbox()
        except Exception as exc:
            return SandboxResult(
                blocked=True,
                blocked_reason=(
                    f"Sandbox auto-setup failed: {exc}. "
                    "Run `python -m app.sandbox.environment --setup-sandbox` manually."
                ),
                validation=validation,
            )

    workspace = get_sandbox_workspace()
    # Each run gets its own directory: concurrent requests used to overwrite
    # one shared script and claim each other's output files as artifacts.
    run_dir = _new_run_dir(workspace)
    script_path = run_dir / ".sandbox_script.py"
    script_path.write_text(final_code, encoding="utf-8")

    env = dict(_build_sandbox_env())
    env.update(_guard_env(workspace, resolved_policy, timeout))
    if inputs:
        for key, value in inputs.items():
            safe_key = "SANDBOX_INPUT_" + re.sub(r"\W", "_", str(key)).upper()
            env[safe_key] = str(value)

    # stdout/stderr go to temp files outside the workspace and are read back
    # capped: capture_output=True held everything in the API's memory, so a
    # print loop could exhaust it before the timeout fired.
    start_time = time.perf_counter()
    with tempfile.TemporaryFile(dir=get_sandbox_root()) as out_file, tempfile.TemporaryFile(
        dir=get_sandbox_root()
    ) as err_file:
        try:
            completed = subprocess.run(
                [str(get_sandbox_python()), str(script_path)],
                cwd=str(run_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out_file,
                stderr=err_file,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            if resolved_policy.audit_log:
                _audit_log("TIMEOUT", clean_code, f"Timed out after {timeout}s")
            partial = _read_capped(out_file, resolved_policy.max_output_bytes)
            return SandboxResult(
                stdout=partial,
                stderr=f"Execution timed out after {timeout}s",
                return_code=-1,
                artifacts=_collect_artifacts(workspace, run_dir, script_path, resolved_policy),
                execution_time_ms=elapsed_ms,
                validation=validation,
            )

        elapsed_ms = int((time.perf_counter() - start_time) * 1000)

        # ── Layer 5: Output Processing ──────────────────────────────────
        stdout = _read_capped(out_file, resolved_policy.max_output_bytes)
        stderr = _read_capped(err_file, resolved_policy.max_output_bytes)

    return_code = completed.returncode if completed.returncode is not None else -1
    if return_code < 0 and not stderr:
        stderr = f"Sandbox process was killed by signal {-return_code} (resource limit exceeded?)"

    artifact_names = _collect_artifacts(workspace, run_dir, script_path, resolved_policy)

    if resolved_policy.audit_log:
        status = "SUCCESS" if return_code == 0 else "ERROR"
        _audit_log(status, clean_code, stdout[:200] if stdout else stderr[:200])

    return SandboxResult(
        stdout=stdout,
        stderr=stderr,
        return_code=return_code,
        artifacts=artifact_names,
        execution_time_ms=elapsed_ms,
        validation=validation,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_default_policy() -> SecurityPolicy:
    """Read the policy level from app config, falling back to STANDARD."""
    try:
        from app.core.config import settings
        policy = get_policy(settings.code_sandbox_policy)
    except Exception:
        policy = STANDARD_POLICY
    return _apply_settings_overrides(policy)


# settings field -> SecurityPolicy field
_SETTINGS_OVERRIDES = {
    "code_sandbox_timeout": "max_execution_time_seconds",
    "code_sandbox_max_memory_mb": "max_memory_mb",
    "code_sandbox_max_output_bytes": "max_output_bytes",
    "code_sandbox_max_files": "max_files_created",
    "code_sandbox_allow_network": "allow_network",
    "code_sandbox_audit_log": "audit_log",
}


def _apply_settings_overrides(policy: SecurityPolicy) -> SecurityPolicy:
    """Apply CODE_SANDBOX_* limits from config on top of a preset policy.

    Only values that are actually set override the preset. The presets are
    shared module-level objects, so this returns a copy.
    """
    try:
        from app.core.config import settings
    except Exception:
        return policy
    changes = {
        policy_field: getattr(settings, settings_field)
        for settings_field, policy_field in _SETTINGS_OVERRIDES.items()
        if getattr(settings, settings_field, None) is not None
    }
    return dataclasses.replace(policy, **changes) if changes else policy


def _guard_env(workspace: Path, policy: SecurityPolicy, timeout: int) -> dict[str, str]:
    """Environment the preamble's resource limits and audit-hook guard read."""
    deny_roots = [str(Path(__file__).resolve().parents[2])]  # the project root
    try:
        deny_roots.append(str(Path.home().resolve()))
    except RuntimeError:
        pass
    return {
        "SANDBOX_WORKSPACE": str(workspace.resolve()),
        "SANDBOX_DENY_ROOTS": os.pathsep.join(deny_roots),
        "SANDBOX_ALLOW_NETWORK": "1" if policy.allow_network else "0",
        "SANDBOX_MAX_MEMORY_MB": str(policy.max_memory_mb),
        "SANDBOX_MAX_FILE_BYTES": str(policy.max_file_size_bytes),
        "SANDBOX_MAX_CPU_SECONDS": str(int(timeout) + 5),
    }


def _new_run_dir(workspace: Path) -> Path:
    runs = workspace / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    _prune_old_runs(runs)
    run_dir = runs / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir()
    return run_dir


def _prune_old_runs(runs: Path) -> None:
    try:
        from app.core.config import settings
        keep = max(int(settings.code_sandbox_keep_runs), 1)
    except Exception:
        keep = 100
    try:
        existing = sorted(p for p in runs.iterdir() if p.is_dir())
    except OSError:
        return
    for old in existing[: max(len(existing) - keep + 1, 0)]:
        shutil.rmtree(old, ignore_errors=True)


def _read_capped(handle: IO[bytes], limit: int) -> str:
    handle.seek(0)
    data = handle.read(limit + 1)
    text = data[:limit].decode("utf-8", errors="replace").strip()
    if len(data) > limit:
        text += "\n... [output truncated]"
    return text


def _collect_artifacts(
    workspace: Path,
    run_dir: Path,
    script_path: Path,
    policy: SecurityPolicy,
) -> list[str]:
    """Files the run created, as paths relative to the workspace."""
    found: list[Path] = []
    for path in sorted(run_dir.rglob("*")):
        relative_parts = path.relative_to(run_dir).parts
        if path == script_path or any(part.startswith(".") for part in relative_parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        if path.stat().st_size > policy.max_file_size_bytes:
            logger.warning("Artifact '%s' exceeds max file size — skipped", path.name)
            continue
        found.append(path)

    if len(found) > policy.max_files_created:
        logger.warning("Sandbox capped artifacts to %d files", policy.max_files_created)
        found = found[: policy.max_files_created]
    return [path.relative_to(workspace).as_posix() for path in found]


def _audit_log(status: str, code: str, detail: str) -> None:
    """Append a line to the sandbox audit log."""
    try:
        log_path = get_sandbox_root() / "audit.log"
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        code_preview = code[:120].replace("\n", "\\n")
        detail_preview = detail[:200].replace("\n", "\\n")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] {status} | {code_preview} | {detail_preview}\n")
    except Exception:
        pass  # audit logging must never break execution
