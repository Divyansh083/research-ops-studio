"""
CLI usage:
    python -m app.ingestion.ingest --path ./data/sample_docs
    python -m app.ingestion.ingest --path ./data/sample_docs --reset
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import settings
from app.graph.llm import get_embeddings


def _chunk_id(file_path: Path, index: int, content: str) -> str:
    digest = hashlib.sha1()
    for part in (str(file_path.resolve()), str(index), content):
        digest.update(part.encode("utf-8", errors="replace"))
        digest.update(b"\0")
    return digest.hexdigest()


# Formats indexed for document search, in the order a folder is walked.
DOCUMENT_SUFFIXES = (".pdf", ".txt", ".docx", ".doc")


def _load_file(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    if suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()
    if suffix == ".docx":
        # python-docx instead of UnstructuredWordDocumentLoader, which stalled
        # for minutes on a one-line .docx (unstructured fetches NLTK data).
        import docx

        document = docx.Document(str(file_path))
        parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n".join(parts).strip()
        return [Document(page_content=text, metadata={"source": str(file_path)})] if text else []
    if suffix == ".doc":
        return UnstructuredWordDocumentLoader(str(file_path)).load()
    raise ValueError(f"Unsupported document type: {suffix}")


def _split_file(file_path: Path, splitter: RecursiveCharacterTextSplitter) -> tuple[list[Document], list[str]]:
    chunks = splitter.split_documents(_load_file(file_path))
    ids: list[str] = []
    for index, chunk in enumerate(chunks):
        chunk.metadata["source"] = str(file_path)
        ids.append(_chunk_id(file_path, index, chunk.page_content))
    return chunks, ids


def _upsert(client: chromadb.ClientAPI, docs: list[Document], ids: list[str]) -> None:
    vectorstore = Chroma(
        client=client,
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
    )
    # Stable ids make ingestion an upsert: running it again without --reset
    # used to add a second copy of every chunk, so retrieval returned repeats.
    vectorstore.add_documents(docs, ids=ids)


def _new_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


def ingest_file(file_path: str) -> int:
    """Index one document for RAG (used for uploads). Returns the chunk count."""
    path = Path(file_path)
    chunks, ids = _split_file(path, _new_splitter())
    if chunks:
        _upsert(chromadb.PersistentClient(path=settings.chroma_persist_dir), chunks, ids)
    return len(chunks)


def ingest_documents(docs_path: str, reset: bool = False) -> int:
    path = Path(docs_path)
    if not path.exists():
        raise FileNotFoundError(f"Path {docs_path} does not exist")

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)

    if reset:
        try:
            client.delete_collection(settings.chroma_collection)
            print(f"Deleted existing collection: {settings.chroma_collection}")
        except Exception:
            pass

    files = [
        file_path
        for suffix in DOCUMENT_SUFFIXES
        for file_path in sorted(path.rglob(f"*{suffix}"))
    ]
    if not files:
        print(f"No PDF, Word (.docx/.doc), or .txt files found in {docs_path}")
        return 0

    splitter = _new_splitter()
    all_docs: list[Document] = []
    all_ids: list[str] = []
    for file_path in files:
        try:
            chunks, ids = _split_file(file_path, splitter)
            all_docs.extend(chunks)
            all_ids.extend(ids)
            print(f"Loaded: {file_path} -> {len(chunks)} chunks")
        except Exception as exc:
            print(f"Error loading {file_path}: {exc}")

    if not all_docs:
        print("No chunks could be loaded; nothing was added.")
        return 0

    _upsert(client, all_docs, all_ids)
    print(
        f"\nIngestion complete: {len(all_docs)} chunks added to "
        f"'{settings.chroma_collection}'"
    )
    return len(all_docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="./data/sample_docs")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing collection first",
    )
    args = parser.parse_args()
    ingest_documents(args.path, args.reset)
