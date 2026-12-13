"""Document ingestion and retrieval (the "R" in RAG)."""

import io
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import SecretStr
from pypdf import PdfReader

from chatbot.config import get_settings

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}

# The free tier embeds 100 chunks per minute, so large files are sent in parts
BATCH_SIZE = 50
RATE_LIMIT_WAIT_SECONDS = 60
RATE_LIMIT_RETRIES = 5


def load_pages(name: str, data: bytes) -> list[Document]:
    """Turn a file into one Document per PDF page, or one for a text file."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type. Use one of: {', '.join(sorted(SUPPORTED_TYPES))}")

    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [
                Document(page_content=page.extract_text() or "", metadata={"source": name, "page": number})
                for number, page in enumerate(reader.pages, start=1)
            ]
        except Exception as e:
            raise ValueError(f"Could not read the PDF: {e}") from e
    else:
        text = data.decode("utf-8-sig", errors="replace")
        pages = [Document(page_content=text, metadata={"source": name})]

    pages = [page for page in pages if page.page_content.strip()]
    if not pages:
        raise ValueError("No text found in the file (scanned PDFs need OCR first).")
    return pages


class DocumentStore:
    """A persistent Chroma collection of document chunks."""

    def __init__(self, embeddings: Embeddings, directory: Path, chunk_size: int = 1000, chunk_overlap: int = 150):
        client = chromadb.PersistentClient(path=str(directory), settings=ChromaSettings(anonymized_telemetry=False))
        self._store = Chroma(client=client, collection_name="documents", embedding_function=embeddings)
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def add_file(self, name: str, data: bytes) -> int:
        """Index a file, replacing any earlier version. Returns the chunk count."""
        chunks = self._splitter.split_documents(load_pages(name, data))
        old_ids = self._store.get(where={"source": name})["ids"]
        # Add before deleting: if embedding fails, the old version survives
        new_ids = [str(uuid.uuid4()) for _ in chunks]
        try:
            for start in range(0, len(chunks), BATCH_SIZE):
                end = start + BATCH_SIZE
                self._add_batch(chunks[start:end], new_ids[start:end])
        except Exception:
            self._store.delete(ids=new_ids)  # do not leave half a file behind
            raise
        if old_ids:
            self._store.delete(ids=old_ids)
        return len(chunks)

    def _add_batch(self, chunks: list[Document], ids: list[str]) -> None:
        """Embed and store one batch, waiting out the per-minute rate limit."""
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                self._store.add_documents(chunks, ids=ids)
                return
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e) or attempt == RATE_LIMIT_RETRIES:
                    raise
                print(f"Rate limit reached, retrying in {RATE_LIMIT_WAIT_SECONDS} seconds")
                time.sleep(RATE_LIMIT_WAIT_SECONDS)

    def list_documents(self) -> list[dict]:
        counts = Counter(meta["source"] for meta in self._store.get(include=["metadatas"])["metadatas"])
        return [{"name": name, "chunks": count} for name, count in sorted(counts.items())]

    def search(self, query: str, k: int) -> list[Document]:
        return self._store.similarity_search(query, k=k)


@lru_cache
def get_store() -> DocumentStore:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = get_settings()
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, api_key=SecretStr(settings.google_api_key)
    )
    return DocumentStore(embeddings, settings.data_dir, settings.chunk_size, settings.chunk_overlap)
