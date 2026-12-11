from __future__ import annotations

import csv
import io
import json
import re
import shutil
from io import StringIO
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.sandbox.environment import get_sandbox_workspace

DATASET_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet", ".pdf", ".docx", ".doc"}
MANIFEST_FILENAME = "manifest.json"
DATASET_DOMAIN_MARKERS = {
    "stock": {"stock", "stocks", "price", "prices", "close", "volume", "market"},
    "sales": {"sales", "sale", "revenue", "product", "units", "region"},
    "weather": {"weather", "temperature", "rainfall", "humidity", "forecast", "city"},
    "employee": {"employee", "employees", "salary", "hr", "department", "performance"},
    "orders": {"order", "orders", "inventory", "customer", "customers", "shipment"},
    "school": {
        "school",
        "schools",
        "student",
        "students",
        "class",
        "grade",
        "grades",
        "attendance",
        "teacher",
        "teachers",
        "score",
        "scores",
        "subject",
    },
}
MATCH_STOPWORDS = {
    "the",
    "and",
    "with",
    "from",
    "that",
    "this",
    "then",
    "into",
    "for",
    "using",
    "dataset",
    "data",
    "python",
    "script",
    "write",
    "execute",
    "analysis",
    "available",
    "local",
    # Action verbs carry no domain meaning. Matching on them made "Create a
    # dataset of ..." reuse an unrelated file named Create_School_Analyze.csv.
    "create",
    "generate",
    "make",
    "build",
    "prepare",
    "analyze",
    "analyse",
    "plot",
    "chart",
    "calculate",
    "compute",
    "code",
    "run",
    "show",
    "give",
    "please",
}
# Extra words left out of generated dataset filenames.
FILENAME_STOPWORDS = MATCH_STOPWORDS | {
    "sample",
    "synthetic",
    "mock",
    "dummy",
    "random",
    "fake",
    "about",
    "some",
    "each",
    "their",
    "rows",
    "records",
    "columns",
    "containing",
    "include",
    "including",
    "table",
    "list",
    "realistic",
}
# Formats pandas can analyse; PDFs and Word files are documents for RAG.
TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}


def get_dataset_root() -> Path:
    root = Path(settings.dataset_root_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_dataset_upload_dir() -> Path:
    upload_dir = Path(settings.dataset_upload_dir).resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


def get_generated_dataset_dir() -> Path:
    generated_dir = get_dataset_root() / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    return generated_dir


def get_generated_dataset_manifest_path() -> Path:
    return get_generated_dataset_dir() / MANIFEST_FILENAME


def discover_local_datasets() -> list[str]:
    datasets: list[str] = []
    root = get_dataset_root()
    manifest_path = get_generated_dataset_manifest_path()
    for path in root.rglob("*"):
        if path.resolve() == manifest_path.resolve():
            continue
        if path.is_file() and path.suffix.lower() in DATASET_EXTENSIONS:
            datasets.append(str(path.resolve()))
    return sorted(datasets)


def _sanitize_filename(filename: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    return cleaned or "dataset.csv"


def _normalize_signature(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokenize_for_matching(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) <= 2 or token in MATCH_STOPWORDS:
            continue
        tokens.add(token)
        if token.endswith("s") and len(token) > 4:
            tokens.add(token[:-1])
    return tokens


# Words that fit a domain's columns but do not identify the domain on their
# own: "cloud GPU prices" is not a stock-market question.
WEAK_DOMAIN_WORDS = {
    "price",
    "prices",
    "close",
    "volume",
    "market",
    "product",
    "units",
    "region",
    "city",
    "performance",
    "department",
    "customer",
    "customers",
    "class",
    "score",
    "scores",
    "subject",
}


def infer_dataset_domain(text: str) -> str | None:
    # Whole words only: substring checks tagged "three" as HR data ("hr"),
    # "community" as sales ("units") and "velocity" as weather ("city").
    words = set(re.findall(r"[a-z0-9]+", text.lower())) - WEAK_DOMAIN_WORDS
    for domain, markers in DATASET_DOMAIN_MARKERS.items():
        if words & markers:
            return domain
    return None


def _stems(tokens: set[str]) -> set[str]:
    return {token[:-1] if token.endswith("s") and len(token) > 4 else token for token in tokens}


def _build_candidate_tokens(
    dataset_path: str,
    summary: str = "",
    columns: list[str] | None = None,
) -> set[str]:
    path = Path(dataset_path)
    candidate_text = " ".join(
        [
            path.stem,
            path.name,
            summary,
            " ".join(columns or []),
        ]
    )
    return _tokenize_for_matching(candidate_text)


def dataset_matches_query(
    query: str,
    dataset_path: str,
    summary: str = "",
    columns: list[str] | None = None,
) -> bool:
    query_tokens = _tokenize_for_matching(query)
    candidate_tokens = _build_candidate_tokens(dataset_path, summary=summary, columns=columns)
    query_domain = infer_dataset_domain(query)
    if query_domain is not None:
        domain_markers = {
            marker for marker in DATASET_DOMAIN_MARKERS[query_domain] if len(marker) > 2
        }
        if candidate_tokens & domain_markers:
            return True
        if "general-purpose" in summary.lower():
            return False

    if query_tokens & candidate_tokens:
        return True
    return False


def choose_dataset_for_query(query: str, dataset_paths: list[str]) -> str | None:
    # Only tabular files: a matched PDF was handed to pandas as "the dataset".
    valid_paths = [
        str(Path(path).resolve())
        for path in dataset_paths
        if Path(path).exists() and Path(path).suffix.lower() in TABULAR_EXTENSIONS
    ]
    if not valid_paths:
        return None

    query_stems = _stems(_tokenize_for_matching(query))
    query_domain = infer_dataset_domain(query)
    best_path: str | None = None
    best_score = 0
    for dataset_path in valid_paths:
        inspected = inspect_dataset_file(dataset_path)
        candidate_tokens = _build_candidate_tokens(
            dataset_path,
            summary=str(inspected.get("summary", "")),
            columns=list(inspected.get("columns", [])),
        )
        # Count shared word stems, not tokens: "prices" and "price" are one word.
        score = len(query_stems & _stems(candidate_tokens))
        if query_domain is not None:
            domain_markers = {
                marker for marker in DATASET_DOMAIN_MARKERS[query_domain] if len(marker) > 2
            }
            if candidate_tokens & domain_markers:
                score += 5
        if score > best_score:
            best_score = score
            best_path = dataset_path

    # One shared word is not enough ("cloud GPU prices" picked stock_prices.csv);
    # require a domain match or two shared words.
    if best_score >= 2:
        return best_path
    if len(valid_paths) == 1:
        query_lower = query.lower()
        generic_dataset_markers = (
            "available dataset",
            "local dataset",
            "the dataset",
            "this dataset",
        )
        if any(marker in query_lower for marker in generic_dataset_markers):
            return valid_paths[0]
    return None


def _load_generated_dataset_manifest() -> list[dict[str, Any]]:
    manifest_path = get_generated_dataset_manifest_path()
    if not manifest_path.exists():
        return []

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def _save_generated_dataset_manifest(entries: list[dict[str, Any]]) -> None:
    manifest_path = get_generated_dataset_manifest_path()
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def find_generated_dataset(query: str, *, exact_only: bool = False) -> dict[str, Any] | None:
    """Find a generated dataset for *query*.

    exact_only=True matches only the same request text; otherwise a fuzzy
    token match is allowed as a fallback.
    """
    signature = _normalize_signature(query)
    entries = _load_generated_dataset_manifest()
    cleaned_entries: list[dict[str, Any]] = []
    
    # 1. Try Exact Signature Match
    match: dict[str, Any] | None = None
    for entry in entries:
        path = entry.get("path")
        if not path or not Path(path).exists():
            continue
        cleaned_entries.append(entry)
        if entry.get("signature") == signature and match is None:
            if dataset_matches_query(
                query,
                str(path),
                summary=str(entry.get("summary", "")),
                columns=list(entry.get("columns", [])),
            ):
                match = entry

    # 2. Try Semantic Token Match (Fuzzy)
    if match is None and not exact_only:
        best_score = 0
        for entry in cleaned_entries:
            path = entry.get("path")
            if not path:
                continue
            if dataset_matches_query(
                query,
                str(path),
                summary=str(entry.get("summary", "")),
                columns=list(entry.get("columns", [])),
            ):
                # Calculate a simple overlap score
                query_tokens = _tokenize_for_matching(query)
                candidate_tokens = _build_candidate_tokens(
                    str(path),
                    summary=str(entry.get("summary", "")),
                    columns=list(entry.get("columns", [])),
                )
                score = len(query_tokens & candidate_tokens)
                if score > best_score:
                    best_score = score
                    match = entry

    if cleaned_entries != entries:
        _save_generated_dataset_manifest(cleaned_entries)
    return match


def _title_case_filename(name: str) -> str:
    stem = Path(name).stem
    words = [w.capitalize() for w in re.split(r"[._-]+", stem) if w]
    if not words:
        words = ["Generated", "Dataset"]
    return "_".join(words) + ".csv"


def generate_dataset_filename(query: str) -> str:
    query = str(query or "").lower()
    tokens = [token for token in re.findall(r"[a-z0-9]+", query) if len(token) > 3 and token not in FILENAME_STOPWORDS]
    if not tokens:
        return "Generated_Dataset.csv"

    selected = "_".join(tokens[:4])
    selected = _sanitize_filename(selected)
    selected = _title_case_filename(selected)
    return selected


def build_dataset_csv(columns: list[str], rows: list[Any]) -> str:
    buffer = StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    
    formatted_rows = []
    for row in rows:
        if isinstance(row, dict):
            formatted_rows.append([row.get(col, "") for col in columns])
        else:
            formatted_rows.append(row)
            
    writer.writerows(formatted_rows)
    return buffer.getvalue()


# Encodings tried, in order, for CSV files that are not valid UTF-8.
# latin-1 maps every byte, so it always succeeds as the last resort.
CSV_FALLBACK_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")

_INSPECT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_INSPECT_CACHE_MAX = 256


def detect_text_encoding(data: bytes) -> str:
    """Return the first encoding in CSV_FALLBACK_ENCODINGS that decodes *data*."""
    for encoding in CSV_FALLBACK_ENCODINGS:
        try:
            data.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def inspect_dataset_file(dataset_path: str) -> dict[str, Any]:
    """Columns, row count and a summary for a dataset file.

    Never raises: GET /api/datasets inspects every file, so one unreadable
    upload (for example a Windows-1252 CSV) used to fail the whole listing.
    Results are cached per (path, mtime, size).
    """
    path = Path(dataset_path).resolve()
    try:
        stat = path.stat()
    except OSError:
        return _inspect_dataset_file_uncached(path)
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    cached = _INSPECT_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    try:
        info = _inspect_dataset_file_uncached(path)
    except Exception as exc:  # malformed file of any kind
        info = {
            "path": str(path),
            "columns": [],
            "row_count": None,
            "summary": f"{path.suffix[1:].upper() or 'File'} detected but inspection failed: {exc}",
        }
    if len(_INSPECT_CACHE) >= _INSPECT_CACHE_MAX:
        _INSPECT_CACHE.clear()
    _INSPECT_CACHE[key] = info
    return dict(info)


def _inspect_dataset_file_uncached(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "path": str(path),
            "columns": [],
            "row_count": None,
            "summary": "Dataset file does not exist.",
        }

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("rb") as raw:
            sample = raw.read(1_048_576)
        # Decode the whole file with the encoding the sample suggests; fall
        # back to latin-1 if a bad byte only appears later in the file.
        encoding = detect_text_encoding(sample)
        try:
            text = path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            text = path.read_text(encoding="latin-1")
        text = text.lstrip("\ufeff")
        with io.StringIO(text, newline="") as handle:
            reader = csv.reader(handle)
            try:
                columns = [str(c).strip() for c in next(reader)]
            except StopIteration:
                columns = []
                row_count = 0
            else:
                row_count = sum(1 for _ in reader)
        return {
            "path": str(path),
            "columns": columns,
            "row_count": row_count,
            "summary": f"CSV dataset with {row_count} rows.",
        }

    if suffix == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], dict):
                columns = list(data[0].keys())
                return {
                    "path": str(path),
                    "columns": columns,
                    "row_count": len(data),
                    "summary": f"JSON dataset with {len(data)} records.",
                }
        except Exception:
            pass
        return {
            "path": str(path),
            "columns": [],
            "row_count": None,
            "summary": "JSON dataset detected.",
        }

    if suffix in {".xlsx", ".xls", ".parquet"}:
        try:
            import pandas as pd
            if suffix == ".parquet":
                # Schema and row count from the footer; no need to load the data.
                import pyarrow.parquet as pq

                parquet_file = pq.ParquetFile(path)
                columns = list(parquet_file.schema_arrow.names)
                row_count = parquet_file.metadata.num_rows
            else:
                df = pd.read_excel(path)
                columns = [str(column) for column in df.columns]
                row_count = len(df)
            return {
                "path": str(path),
                "columns": columns,
                "row_count": row_count,
                "summary": f"{suffix[1:].upper()} dataset with {row_count} rows.",
            }
        except ImportError:
            return {
                "path": str(path),
                "columns": [],
                "row_count": None,
                "summary": f"{suffix[1:].upper()} file detected (Pandas not available for deep inspection).",
            }
        except Exception as e:
            return {
                "path": str(path),
                "columns": [],
                "row_count": None,
                "summary": f"{suffix[1:].upper()} file detected but inspection failed: {e}",
            }

    if suffix == ".pdf":
        return {
            "path": str(path),
            "columns": [],
            "row_count": None,
            "summary": "PDF Document - Recommended for RAG tasks.",
        }

    if suffix in {".docx", ".doc"}:
        return {
            "path": str(path),
            "columns": [],
            "row_count": None,
            "summary": "Word Document - Recommended for RAG tasks.",
        }

    return {
        "path": str(path),
        "columns": [],
        "row_count": None,
        "summary": f"Dataset file detected: {path.name}",
    }


def save_generated_dataset(
    filename: str,
    content: str,
    source_query: str,
    summary: str,
    columns: list[str],
    row_count: int,
    reusable: bool = True,
) -> dict[str, Any]:
    """Write a generated CSV and remember which request it answers.

    reusable=False keeps it out of the manifest: placeholder data must not be
    served again when the same request could be answered properly later.
    """
    generated_dir = get_generated_dataset_dir()
    base_name = _sanitize_filename(filename)
    if Path(base_name).suffix.lower() != ".csv":
        base_name = f"{Path(base_name).stem}.csv"

    signature = _normalize_signature(source_query)
    # Same request text: keep the earlier file. A fuzzy match here used to
    # discard the dataset that was just generated in favour of an older,
    # merely similar one, while reporting it as newly created.
    existing = find_generated_dataset(source_query, exact_only=True) if reusable else None
    if existing is not None:
        return existing

    target = generated_dir / base_name
    counter = 1
    while target.exists():
        target = generated_dir / f"{Path(base_name).stem}_{counter}.csv"
        counter += 1

    target.write_text(content, encoding="utf-8")
    entry = {
        "signature": signature,
        "path": str(target.resolve()),
        "source_query": source_query,
        "summary": summary,
        "columns": columns,
        "row_count": row_count,
    }
    if reusable:
        manifest = _load_generated_dataset_manifest()
        manifest.append(entry)
        _save_generated_dataset_manifest(manifest)
    return entry


def normalize_csv_bytes(content: bytes) -> bytes:
    """Re-encode CSV bytes as UTF-8 without a BOM.

    Generated code reads datasets with pd.read_csv(path), which assumes UTF-8:
    an Excel-exported (cp1252) CSV crashed it, and a BOM leaked into the first
    column name the LLM was told to use.
    """
    encoding = detect_text_encoding(content)
    text = content.decode(encoding)
    return text.lstrip("\ufeff").encode("utf-8")


def save_uploaded_dataset(filename: str, content: bytes) -> str:
    upload_dir = get_dataset_upload_dir()
    base_name = _sanitize_filename(filename)
    if Path(base_name).suffix.lower() == ".csv":
        content = normalize_csv_bytes(content)
    target = upload_dir / base_name

    if target.exists() and target.read_bytes() == content:
        return str(target.resolve())

    counter = 1
    while target.exists():
        target = upload_dir / f"{Path(base_name).stem}_{counter}{Path(base_name).suffix}"
        counter += 1

    target.write_bytes(content)
    return str(target.resolve())


def prepare_dataset_for_code_exec(dataset_path: str) -> str:
    source = Path(dataset_path).resolve()
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")

    dataset_dir = get_sandbox_workspace() / "datasets"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    target_name = _sanitize_filename(source.name)
    target = dataset_dir / target_name

    if not target.exists() or source.read_bytes() != target.read_bytes():
        shutil.copy2(source, target)

    return str(target.resolve())
