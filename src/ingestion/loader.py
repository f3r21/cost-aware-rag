"""PDF loading with metadata preservation."""

import logging
from collections.abc import Iterator
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_pdf(path: Path) -> list[Document]:
    """Load a single PDF, attaching source filename and page number metadata."""
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["doc_id"] = path.stem
    return docs


def load_directory(directory: Path) -> Iterator[Document]:
    """Yield all documents from PDFs in the given directory (non-recursive).

    A PDF that fails to parse (truncated, malformed) is skipped with a warning
    so one bad file cannot abort ingestion of the whole corpus.
    """
    for pdf in sorted(directory.glob("*.pdf")):
        try:
            yield from load_pdf(pdf)
        except Exception as exc:  # noqa: BLE001 - one bad PDF must not abort ingest
            logger.warning("skipping unreadable PDF %s: %s", pdf.name, exc)
