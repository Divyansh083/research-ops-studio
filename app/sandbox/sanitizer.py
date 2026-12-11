"""
Input sanitisation and code pre-processing.

Layer 1 of the defense model — cleans and validates everything
*before* it reaches the AST validators.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from app.sandbox.models import InputType, Violation, ViolationLevel


# ---------------------------------------------------------------------------
# Code sanitisation
# ---------------------------------------------------------------------------


def sanitize_code(raw: str, *, max_length: int = 100_000) -> tuple[str, list[str]]:
    """
    Clean up raw code text before AST validation.

    Returns ``(cleaned_code, warnings_list)``.
    """
    warnings: list[str] = []

    # 1. Strip markdown code fences
    text = _strip_code_fences(raw)

    # 2. Normalise line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. Remove null bytes (common injection vector)
    if "\x00" in text:
        text = text.replace("\x00", "")
        warnings.append("Removed null bytes from code input")

    # 4. Length limit
    if len(text) > max_length:
        text = text[:max_length]
        warnings.append(
            f"Code truncated to {max_length:,} characters (was {len(raw):,})"
        )

    # 5. Ensure trailing newline (Python's parser expects it)
    if text and not text.endswith("\n"):
        text += "\n"

    return text, warnings


def _strip_code_fences(raw: str) -> str:
    """Remove markdown ``` fences wrapping the code."""
    text = raw.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()
    # Drop first fence line
    if lines:
        lines = lines[1:]
    # Drop last fence line
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Input sanitisation
# ---------------------------------------------------------------------------


def sanitize_input(
    value: Any,
    expected_type: InputType,
    *,
    max_string_length: int = 10_000,
    max_list_length: int = 1_000,
    max_json_depth: int = 10,
    max_json_size: int = 100_000,
    number_range: tuple[float, float] | None = None,
) -> tuple[Any, list[Violation]]:
    """
    Validate and coerce a single input value.

    Returns ``(sanitized_value, list_of_violations)``.
    An empty violations list means the input is clean.
    """
    violations: list[Violation] = []

    if expected_type is InputType.STRING:
        return _sanitize_string(value, max_string_length, violations)

    if expected_type is InputType.NUMBER:
        return _sanitize_number(value, number_range, violations)

    if expected_type is InputType.LIST:
        return _sanitize_list(value, max_list_length, violations)

    if expected_type is InputType.JSON:
        return _sanitize_json(value, max_json_depth, max_json_size, violations)

    if expected_type is InputType.DATASET_PATH:
        return _sanitize_dataset_path(value, violations)

    if expected_type is InputType.BOOLEAN:
        return _sanitize_boolean(value, violations)

    violations.append(
        Violation(
            level=ViolationLevel.BLOCK,
            rule="unknown_input_type",
            detail=f"Unknown input type: {expected_type}",
        )
    )
    return value, violations


# ---------------------------------------------------------------------------
# Type-specific sanitisers
# ---------------------------------------------------------------------------


def _sanitize_string(
    value: Any, max_length: int, violations: list[Violation]
) -> tuple[str, list[Violation]]:
    if not isinstance(value, str):
        try:
            value = str(value)
            violations.append(
                Violation(
                    level=ViolationLevel.WARN,
                    rule="input_coerced",
                    detail=f"Non-string input coerced to string: {type(value).__name__}",
                )
            )
        except Exception:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_invalid",
                    detail="Input cannot be converted to string",
                )
            )
            return "", violations

    if len(value) > max_length:
        value = value[:max_length]
        violations.append(
            Violation(
                level=ViolationLevel.WARN,
                rule="input_truncated",
                detail=f"String input truncated to {max_length:,} characters",
            )
        )

    # Remove null bytes
    if "\x00" in value:
        value = value.replace("\x00", "")
        violations.append(
            Violation(
                level=ViolationLevel.WARN,
                rule="input_sanitized",
                detail="Null bytes removed from string input",
            )
        )

    return value, violations


def _sanitize_number(
    value: Any,
    allowed_range: tuple[float, float] | None,
    violations: list[Violation],
) -> tuple[float | int, list[Violation]]:
    if isinstance(value, bool):
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_invalid",
                detail="Boolean is not accepted as a number",
            )
        )
        return 0, violations

    if isinstance(value, (int, float)):
        num = value
    elif isinstance(value, str):
        try:
            num = int(value) if "." not in value else float(value)
        except ValueError:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_invalid",
                    detail=f"Cannot parse '{value}' as a number",
                )
            )
            return 0, violations
    else:
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_invalid",
                detail=f"Expected number, got {type(value).__name__}",
            )
        )
        return 0, violations

    if isinstance(num, float) and (math.isnan(num) or math.isinf(num)):
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_invalid",
                detail="NaN and Infinity are not accepted as input numbers",
            )
        )
        return 0, violations

    if allowed_range is not None:
        lo, hi = allowed_range
        if not (lo <= num <= hi):
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_out_of_range",
                    detail=f"Number {num} is outside allowed range [{lo}, {hi}]",
                )
            )
            return 0, violations

    return num, violations


def _sanitize_list(
    value: Any, max_length: int, violations: list[Violation]
) -> tuple[list, list[Violation]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_invalid",
                    detail="String input could not be parsed as a JSON list",
                )
            )
            return [], violations

    if not isinstance(value, list):
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_invalid",
                detail=f"Expected list, got {type(value).__name__}",
            )
        )
        return [], violations

    if len(value) > max_length:
        value = value[:max_length]
        violations.append(
            Violation(
                level=ViolationLevel.WARN,
                rule="input_truncated",
                detail=f"List truncated to {max_length:,} elements",
            )
        )

    return value, violations


def _sanitize_json(
    value: Any,
    max_depth: int,
    max_size: int,
    violations: list[Violation],
) -> tuple[Any, list[Violation]]:
    if isinstance(value, str):
        if len(value) > max_size:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_too_large",
                    detail=f"JSON string exceeds max size ({len(value):,} > {max_size:,})",
                )
            )
            return None, violations
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="input_invalid",
                    detail=f"Invalid JSON: {exc}",
                )
            )
            return None, violations

    # Check depth
    depth = _json_depth(value)
    if depth > max_depth:
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_too_deep",
                detail=f"JSON nesting depth {depth} exceeds max {max_depth}",
            )
        )
        return None, violations

    return value, violations


def _json_depth(obj: Any, current: int = 1) -> int:
    if isinstance(obj, dict):
        if not obj:
            return current
        return max(_json_depth(v, current + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return current
        return max(_json_depth(v, current + 1) for v in obj)
    return current


def _sanitize_dataset_path(
    value: Any, violations: list[Violation]
) -> tuple[str, list[Violation]]:
    if not isinstance(value, str):
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="input_invalid",
                detail=f"Dataset path must be a string, got {type(value).__name__}",
            )
        )
        return "", violations

    # Path traversal prevention
    normalized = value.replace("\\", "/")
    if ".." in normalized.split("/"):
        violations.append(
            Violation(
                level=ViolationLevel.BLOCK,
                rule="path_traversal",
                detail="Dataset path contains '..' — path traversal blocked",
            )
        )
        return "", violations

    # Path boundary enforcement
    path = Path(value).resolve()
    try:
        from app.core.config import settings
        dataset_root = Path(settings.dataset_root_dir).resolve()
        if not path.is_relative_to(dataset_root):
            violations.append(
                Violation(
                    level=ViolationLevel.BLOCK,
                    rule="path_traversal",
                    detail="Dataset path resides outside the allowed dataset root directory",
                )
            )
            return "", violations
    except ImportError:
        pass

    # Existence check
    if not path.exists():
        violations.append(
            Violation(
                level=ViolationLevel.WARN,
                rule="path_not_found",
                detail=f"Dataset path does not exist: {value}",
            )
        )

    return str(path), violations


def _sanitize_boolean(
    value: Any, violations: list[Violation]
) -> tuple[bool, list[Violation]]:
    if isinstance(value, bool):
        return value, violations
    if isinstance(value, str):
        if value.lower() in ("true", "1", "yes"):
            return True, violations
        if value.lower() in ("false", "0", "no"):
            return False, violations
    if isinstance(value, (int, float)):
        return bool(value), violations

    violations.append(
        Violation(
            level=ViolationLevel.BLOCK,
            rule="input_invalid",
            detail=f"Cannot interpret '{value}' as boolean",
        )
    )
    return False, violations


# ---------------------------------------------------------------------------
# Safe preamble injection
# ---------------------------------------------------------------------------


_SAFE_PREAMBLE = r'''
# ── Sandbox Safe Preamble (auto-injected) ──────────────────────────────
import os as _sandbox_os
import sys as _sandbox_sys


def _sandbox_apply_limits():
    # Hard resource caps, set before anything heavy is imported. Soft == hard,
    # so the script cannot raise them again.
    try:
        import resource
    except ImportError:  # Windows has no rlimits
        return

    def _cap(kind, value):
        if value <= 0:
            return
        try:
            _soft, hard = resource.getrlimit(kind)
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(kind, (value, value))
        except (ValueError, OSError):
            pass

    env = _sandbox_os.environ
    _cap(resource.RLIMIT_AS, int(env.get("SANDBOX_MAX_MEMORY_MB") or 0) * 1024 * 1024)
    _cap(resource.RLIMIT_FSIZE, int(env.get("SANDBOX_MAX_FILE_BYTES") or 0))
    _cap(resource.RLIMIT_CPU, int(env.get("SANDBOX_MAX_CPU_SECONDS") or 0))
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ValueError, OSError):
        pass


_sandbox_apply_limits()

# Force non-interactive matplotlib backend
_sandbox_os.environ.setdefault("PYTHONNOUSERSITE", "1")
_sandbox_os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
_sandbox_os.environ.setdefault("MPLBACKEND", "Agg")

try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as _sandbox_plt
    from matplotlib.figure import Figure as _sandbox_Figure

    _sandbox_plot_dir = _sandbox_os.getenv("CODE_EXEC_PLOT_DIR", _sandbox_os.getcwd())
    _sandbox_os.makedirs(_sandbox_plot_dir, exist_ok=True)
    _sandbox_orig_show = _sandbox_plt.show
    _sandbox_orig_figure_savefig = _sandbox_Figure.savefig

    def _sandbox_capture_savefig(self, *args, **kwargs):
        setattr(self, "_sandbox_saved_explicitly", True)
        return _sandbox_orig_figure_savefig(self, *args, **kwargs)

    _sandbox_Figure.savefig = _sandbox_capture_savefig

    def _sandbox_capture_show(*args, **kwargs):
        for _i, _num in enumerate(_sandbox_plt.get_fignums(), 1):
            _sandbox_fig = _sandbox_plt.figure(_num)
            if getattr(_sandbox_fig, "_sandbox_saved_explicitly", False):
                continue
            _sandbox_fig.savefig(
                _sandbox_os.path.join(_sandbox_plot_dir, f"figure_{_i}.png"),
                dpi=150, bbox_inches="tight",
            )
        _sandbox_plt.close("all")

    _sandbox_plt.show = _sandbox_capture_show
except ImportError:
    pass


def _sandbox_install_guard():
    # Runtime backstop (PEP 578 audit hook) for what static checks can miss:
    # no processes, no network, no ctypes, writes only inside the workspace,
    # and no reads of the project, the home directory or other processes.
    # Audit hooks cannot be removed once added.
    import os
    import sys

    env = os.environ
    realpath = os.path.realpath
    sep = os.sep

    def _roots(raw):
        return [realpath(item) for item in raw.split(os.pathsep) if item]

    workspace = realpath(env.get("SANDBOX_WORKSPACE") or os.getcwd())
    read_roots = [workspace] + _roots(env.get("SANDBOX_READ_ROOTS", ""))
    for prefix in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix}:
        if prefix:
            read_roots.append(realpath(prefix))
    write_roots = [workspace, realpath(os.devnull)]
    deny_roots = _roots(env.get("SANDBOX_DENY_ROOTS", ""))
    allow_network = env.get("SANDBOX_ALLOW_NETWORK") == "1"
    own_pid = str(os.getpid())
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    busy = [False]

    process_events = {
        "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
        "os.spawn", "os.fork", "os.forkpty", "pty.spawn", "os.startfile",
        "os.kill", "os.killpg", "os.link", "os.symlink",
        "sys.settrace", "sys.setprofile",
        "gc.get_objects", "gc.get_referrers", "gc.get_referents",
    }
    network_events = {
        "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
        "socket.gethostbyaddr", "socket.sendto", "socket.sendmsg",
        "socket.bind", "urllib.Request", "http.client.connect",
        "ftplib.connect", "smtplib.connect", "imaplib.open", "poplib.connect",
        "telnetlib.Telnet.open", "webbrowser.open",
    }
    # event -> (indexes of paths that are read, indexes of paths that are written)
    path_events = {
        "os.listdir": ((0,), ()),
        "os.scandir": ((0,), ()),
        "os.chdir": ((0,), ()),
        "os.getxattr": ((0,), ()),
        "os.listxattr": ((0,), ()),
        "glob.glob": ((0,), ()),
        "glob.glob/2": ((0, 2), ()),
        "os.remove": ((), (0,)),
        "os.rmdir": ((), (0,)),
        "os.mkdir": ((), (0,)),
        "os.chmod": ((), (0,)),
        "os.chown": ((), (0,)),
        "os.chflags": ((), (0,)),
        "os.lchflags": ((), (0,)),
        "os.truncate": ((), (0,)),
        "os.utime": ((), (0,)),
        "os.setxattr": ((), (0,)),
        "os.removexattr": ((), (0,)),
        "os.rename": ((), (0, 1)),
        "shutil.rmtree": ((), (0,)),
        "shutil.chown": ((), (0,)),
        "shutil.copyfile": ((0,), (1,)),
        "shutil.copymode": ((0,), (1,)),
        "shutil.copystat": ((0,), (1,)),
        "shutil.copytree": ((0,), (1,)),
        "shutil.move": ((), (0, 1)),
        "shutil.make_archive": ((2,), (0,)),
        "shutil.unpack_archive": ((0,), (1,)),
    }

    def _within(path, root):
        return path == root or path.startswith(root.rstrip(sep) + sep)

    def _resolve(target):
        if target is None:
            return realpath(os.getcwd())
        if isinstance(target, int):
            return None  # an already-open file descriptor
        try:
            target = os.fsdecode(os.fspath(target))
        except TypeError:
            return None
        if any(char in target for char in "*?["):
            # glob pattern: judge the directory part before the first wildcard
            cut = min(target.find(char) for char in "*?[" if char in target)
            target = os.path.dirname(target[:cut]) or "."
        return realpath(target)

    def _can_read(path):
        if any(_within(path, root) for root in read_roots):
            return True
        proc = sep + "proc" + sep
        if path.startswith(proc):
            pid = path[len(proc):].split(sep, 1)[0]
            if pid.isdigit() and pid != own_pid:
                return False  # another process: environ, cmdline, cwd, fds
        return not any(_within(path, root) for root in deny_roots)

    def _can_write(path):
        return any(_within(path, root) for root in write_roots)

    def _check(target, write):
        path = _resolve(target)
        if path is None:
            return
        if write and not _can_write(path):
            raise PermissionError(
                f"Sandbox policy: writing outside the sandbox workspace is not allowed ({target!r})"
            )
        if not write and not _can_read(path):
            raise PermissionError(f"Sandbox policy: reading {target!r} is not allowed")

    def _hook(event, args):
        if busy[0]:
            return
        if event in process_events:
            raise PermissionError(f"Sandbox policy: '{event}' is not allowed")
        if event in network_events:
            if allow_network:
                return
            raise PermissionError("Sandbox policy: network access is disabled")
        if event.startswith("ctypes."):
            raise PermissionError("Sandbox policy: ctypes is not allowed")
        if event != "open" and event not in path_events:
            return
        busy[0] = True
        try:
            if event == "open":
                target, mode, flags = (tuple(args) + (None, None, None))[:3]
                write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                    isinstance(flags, int) and bool(flags & write_flags)
                )
                _check(target, write)
                return
            reads, writes = path_events[event]
            for index in reads:
                if index < len(args):
                    _check(args[index], False)
            for index in writes:
                if index < len(args):
                    _check(args[index], True)
        finally:
            busy[0] = False

    sys.addaudithook(_hook)


if _sandbox_os.environ.get("SANDBOX_WORKSPACE"):
    _sandbox_install_guard()

# ── End Preamble ───────────────────────────────────────────────────────
'''


def inject_safe_preamble(code: str) -> str:
    """Prepend the safe preamble to user code."""
    # Don't double-inject
    if "Sandbox Safe Preamble" in code:
        return code
    return _SAFE_PREAMBLE + "\n" + code
