"""PDF loading with metadata preservation."""

from collections.abc import Iterator
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(path: Path) -> list[Document]:
    """Load a single PDF, attaching source filename and page number metadata."""
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    for d in docs:
        d.metadata["source"] = path.name
        d.metadata["doc_id"] = path.stem
    return docs


def load_directory(directory: Path) -> Iterator[Document]:
    """Yield all documents from PDFs in the given directory (non-recursive)."""
    for pdf in sorted(directory.glob("*.pdf")):
        yield from load_pdf(pdf)
