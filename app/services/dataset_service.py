from pathlib import Path
from typing import Any

from app.tools.dataset_registry import (
    DATASET_EXTENSIONS,
    discover_local_datasets,
    get_dataset_root,
    inspect_dataset_file,
)


class DatasetPathError(ValueError):
    """A client-supplied dataset path that must be refused (HTTP 400)."""


def resolve_selected_dataset_path(dataset_path: str | None) -> str | None:
    """Validate a client-supplied ``selected_dataset_path``.

    The path must name a dataset file inside the dataset root. Any existing
    file used to be accepted, and code execution then copied it into the
    sandbox workspace, where /api/sandbox/files served it back: a read of any
    file the API process could open.

    Returns ``None`` when no path was given or the file no longer exists (a
    stale selection in the browser), and raises ``DatasetPathError`` for a path
    outside the dataset root or one that is not a supported dataset file.
    """
    if not dataset_path or not dataset_path.strip():
        return None
    path = Path(dataset_path.strip()).expanduser().resolve()
    if not path.is_relative_to(get_dataset_root()):
        raise DatasetPathError("selected_dataset_path must point to a file inside the dataset folder.")
    if not path.exists():
        return None
    if not path.is_file() or path.suffix.lower() not in DATASET_EXTENSIONS:
        raise DatasetPathError(
            "selected_dataset_path must be a dataset file "
            f"({', '.join(sorted(DATASET_EXTENSIONS))})."
        )
    return str(path)


# Backwards-compatible name used by the routers.
_resolve_dataset_path = resolve_selected_dataset_path


def serialize_dataset(path: str) -> dict[str, Any]:
    resolved = str(Path(path).resolve())
    info = inspect_dataset_file(resolved)
    return {
        "path": resolved,
        "name": Path(resolved).name,
        "group": Path(resolved).parent.name,
        "summary": info.get("summary"),
        "row_count": info.get("row_count"),
        "columns": info.get("columns", []),
    }


def list_datasets() -> list[dict[str, Any]]:
    return [serialize_dataset(path) for path in discover_local_datasets()]
