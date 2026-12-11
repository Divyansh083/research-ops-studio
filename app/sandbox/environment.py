from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import venv
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from app.core.config import settings

# openpyxl and pyarrow let generated code read the .xlsx and .parquet datasets
# the upload endpoint accepts. Packages missing from the host env are skipped.
SANDBOX_PACKAGES = ["pandas", "numpy", "matplotlib", "openpyxl", "pyarrow"]

# Only these variables reach generated code. Copying os.environ leaked every
# secret of the API process (GROQ_API_KEY, cloud credentials) to the script.
_PASSTHROUGH_ENV = (
    "PATH",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "LC_NUMERIC",
    "LC_TIME",
    "TZ",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
)

_READY_CACHE: set[str] = set()


def get_sandbox_root() -> Path:
    return Path(settings.code_sandbox_dir).resolve()


def get_sandbox_workspace() -> Path:
    workspace = get_sandbox_root() / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def get_sandbox_site_packages() -> Path:
    if os.name == "nt":
        site_packages = get_sandbox_root() / ".venv" / "Lib" / "site-packages"
    else:
        version_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
        site_packages = get_sandbox_root() / ".venv" / "lib" / version_dir / "site-packages"
    site_packages.mkdir(parents=True, exist_ok=True)
    return site_packages


def get_sandbox_python() -> Path:
    if settings.code_sandbox_python:
        return Path(settings.code_sandbox_python).expanduser().resolve()

    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    python_name = "python.exe" if os.name == "nt" else "python"
    return get_sandbox_root() / ".venv" / scripts_dir / python_name


def _build_sandbox_env() -> dict[str, str]:
    env = {key: os.environ[key] for key in _PASSTHROUGH_ENV if key in os.environ}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["MPLBACKEND"] = "Agg"
    # One BLAS/OpenMP thread: keeps the address-space limit meaningful and
    # stops one script from taking every core of the API host.
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    # Arrow's jemalloc reserves large virtual ranges that trip RLIMIT_AS.
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"

    sandbox_root = get_sandbox_root()
    workspace = get_sandbox_workspace()
    env["MPLCONFIGDIR"] = str(workspace / ".mpl_config")
    tmp_dir = workspace / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        env[key] = str(tmp_dir)
    # Keep ~ inside the workspace, so expanduser() cannot reach the real home.
    env["HOME"] = str(workspace)
    env["USERPROFILE"] = str(workspace)

    venv_dir = sandbox_root / ".venv"
    env["VIRTUAL_ENV"] = str(venv_dir)
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    env["PATH"] = str(venv_dir / scripts_dir) + os.pathsep + env.get("PATH", "")
    return env


def _run_command(
    command: list[str],
    cwd: Path,
    timeout: int,
    env: dict[str, str] | None = None,
) -> str:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()
    output = "\n".join(part for part in (stdout, stderr) if part)
    if completed.returncode != 0:
        raise RuntimeError(output or f"Command failed with exit code {completed.returncode}")
    return output


def _requirement_is_active(requirement_text: str) -> bool:
    requirement = Requirement(requirement_text)
    if requirement.marker is None:
        return True
    return requirement.marker.evaluate()


def _iter_required_distributions() -> list[metadata.Distribution]:
    queue = list(SANDBOX_PACKAGES)
    seen: set[str] = set()
    distributions: list[metadata.Distribution] = []

    while queue:
        requirement_name = queue.pop(0)
        try:
            distribution = metadata.distribution(requirement_name)
        except metadata.PackageNotFoundError:
            # Skip optional packages that are not installed in the host environment.
            continue
        canonical_name = canonicalize_name(distribution.metadata["Name"])
        if canonical_name in seen:
            continue
        seen.add(canonical_name)
        distributions.append(distribution)

        for dependency in distribution.requires or []:
            if not _requirement_is_active(dependency):
                continue
            queue.append(Requirement(dependency).name)

    return distributions


def _copy_distribution_into_sandbox(distribution: metadata.Distribution) -> None:
    target_site_packages = get_sandbox_site_packages()
    files = distribution.files or []
    for relative_file in files:
        source = Path(distribution.locate_file(relative_file))
        destination = target_site_packages / relative_file
        try:
            if source.is_dir():
                shutil.copytree(source, destination, dirs_exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        except PermissionError:
            if destination.exists():
                pass
            else:
                raise


def _bootstrap_packages_from_host_python() -> None:
    for distribution in _iter_required_distributions():
        _copy_distribution_into_sandbox(distribution)


def setup_sandbox() -> str:
    """Create the sandbox virtual-environment and provision data-science packages."""
    sandbox_root = get_sandbox_root()
    venv_dir = sandbox_root / ".venv"
    if not venv_dir.exists():
        venv.create(str(venv_dir), with_pip=False, clear=False)
    _READY_CACHE.clear()
    _bootstrap_packages_from_host_python()
    get_sandbox_workspace()  # ensure workspace directory exists
    if sandbox_ready():
        return "Sandbox ready — virtual-env created and packages bootstrapped."
    return "Sandbox created but package verification could not be confirmed."


def sandbox_ready() -> bool:
    """True when the sandbox interpreter can import the data-science stack.

    The import check spawns Python (~1 s), so a success is cached per
    interpreter path; setup_sandbox() clears the cache.
    """
    python_path = get_sandbox_python()
    if not python_path.exists():
        return False
    cache_key = str(python_path)
    if cache_key in _READY_CACHE:
        return True
    try:
        _run_command(
            [str(python_path), "-c", "import pandas, numpy, matplotlib; print('ok')"],
            cwd=get_sandbox_root(),
            timeout=60,
            env=_build_sandbox_env(),
        )
    except Exception:
        return False
    _READY_CACHE.add(cache_key)
    return True


def sandbox_packages_ready() -> bool:
    return sandbox_ready()


def install_packages(packages: list[str]) -> str:
    """Dynamically install pip packages into the sandbox."""
    if not packages:
        return "No packages requested for installation."

    python_path = get_sandbox_python()
    if not python_path.exists():
        setup_sandbox()

    try:
        _run_command(
            [str(python_path), "-m", "pip", "install", "--no-input", *packages],
            cwd=get_sandbox_root(),
            timeout=600,
            env=_build_sandbox_env(),
        )
        _READY_CACHE.clear()
        return f"Successfully installed: {', '.join(packages)}"
    except Exception as exc:
        raise RuntimeError(f"Failed to install packages {packages}: {exc}") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--setup-sandbox",
        action="store_true",
        help="Create the local code sandbox virtual environment and provision its packages.",
    )
    args = parser.parse_args()

    if args.setup_sandbox:
        print(setup_sandbox())
    else:
        print(get_sandbox_python())
