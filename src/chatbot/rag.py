"""Document ingestion and retrieval (the "R" in RAG)."""

import io
import math
import re
import threading
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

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


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def keyword_search(query: str, docs: list[Document], k: int) -> list[Document]:
    """BM25: favours chunks with the query's words, especially the rare ones."""
    words = [Counter(tokenize(doc.page_content)) for doc in docs]
    if not words:
        return []
    lengths = [sum(count.values()) for count in words]
    average = sum(lengths) / len(lengths) or 1
    scores = [0.0] * len(docs)
    for term in set(tokenize(query)):
        matching = sum(1 for count in words if term in count)
        rarity = math.log(1 + (len(docs) - matching + 0.5) / (matching + 0.5))
        for i, count in enumerate(words):
            if term in count:
                length_penalty = 1.5 * (0.25 + 0.75 * lengths[i] / average)
                scores[i] += rarity * count[term] * 2.5 / (count[term] + length_penalty)
    best = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in best[:k] if scores[i] > 0]


def fuse(rankings: list[list[Document]], k: int) -> list[Document]:
    """Reciprocal rank fusion: merge rankings by position, as their scores do not compare."""
    scores: dict = {}
    found: dict = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            scores[key] = scores.get(key, 0.0) + 1 / (60 + rank)
            found[key] = doc
    return [found[key] for key in sorted(scores, key=lambda key: scores[key], reverse=True)[:k]]


class DocumentStore:
    """A persistent Chroma collection of document chunks."""

    def __init__(self, embeddings: Embeddings, directory: Path, chunk_size: int = 1000, chunk_overlap: int = 150):
        client = chromadb.PersistentClient(path=str(directory), settings=ChromaSettings(anonymized_telemetry=False))
        self._store = Chroma(client=client, collection_name="documents", embedding_function=embeddings)
        self._splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._lock = threading.Lock()  # one file is indexed at a time

    def add_file(self, name: str, data: bytes, session: str = "") -> int:
        """Index a file for a session, replacing any earlier version. Returns the chunk count."""
        chunks = self.prepare(name, data, session)
        self.index(name, chunks)
        return len(chunks)

    def prepare(self, name: str, data: bytes, session: str = "") -> list[Document]:
        """Read and split a file. Fast, and raises ValueError for a bad file."""
        chunks = self._splitter.split_documents(load_pages(name, data))
        for chunk in chunks:
            chunk.metadata["session"] = session  # a file belongs to the session that uploaded it
        return chunks

    def index(
        self,
        name: str,
        chunks: list[Document],
        on_progress: Optional[Callable[[int], None]] = None,
        on_wait: Optional[Callable[[int], None]] = None,
    ) -> None:
        """Embed and store chunks. Slow for large files."""
        with self._lock:
            self._index(name, chunks, on_progress or (lambda _: None), on_wait or (lambda _: None))

    def _index(
        self, name: str, chunks: list[Document], on_progress: Callable[[int], None], on_wait: Callable[[int], None]
    ) -> None:
        on_progress(0)
        session = chunks[0].metadata["session"] if chunks else ""
        old_ids = self._store.get(where={"$and": [{"source": name}, {"session": session}]})["ids"]
        # Add before deleting: if embedding fails, the old version survives
        new_ids = [str(uuid.uuid4()) for _ in chunks]
        try:
            for start in range(0, len(chunks), BATCH_SIZE):
                end = start + BATCH_SIZE
                self._add_batch(chunks[start:end], new_ids[start:end], on_wait)
                on_progress(min(end, len(chunks)))
        except Exception:
            self._store.delete(ids=new_ids)  # do not leave half a file behind
            raise
        if old_ids:
            self._store.delete(ids=old_ids)

    def _add_batch(self, chunks: list[Document], ids: list[str], on_wait: Callable[[int], None]) -> None:
        """Embed and store one batch, waiting out the per-minute rate limit."""
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                self._store.add_documents(chunks, ids=ids)
                return
            except Exception as e:
                if "RESOURCE_EXHAUSTED" not in str(e) or attempt == RATE_LIMIT_RETRIES:
                    raise
                print(f"Rate limit reached, retrying in {RATE_LIMIT_WAIT_SECONDS} seconds")
                on_wait(RATE_LIMIT_WAIT_SECONDS)
                time.sleep(RATE_LIMIT_WAIT_SECONDS)

    def list_documents(self, session: str = "") -> list[dict]:
        metadatas = self._store.get(where={"session": session}, include=["metadatas"])["metadatas"]
        counts = Counter(meta["source"] for meta in metadatas)
        return [{"name": name, "chunks": count} for name, count in sorted(counts.items())]

    def delete_session(self, session: str) -> None:
        """Forget every file a session uploaded."""
        ids = self._store.get(where={"session": session})["ids"]
        if ids:
            self._store.delete(ids=ids)

    def clear(self) -> None:
        """Forget everything. Sessions do not survive a restart, so neither do their files."""
        ids = self._store.get()["ids"]
        if ids:
            self._store.delete(ids=ids)

    def search(self, query: str, k: int, session: str = "") -> list[Document]:
        """Hybrid search over one session's files: meaning (vectors) and exact words (BM25)."""
        stored = self._store.get(where={"session": session}, include=["documents", "metadatas"])
        docs = [Document(page_content=text, metadata=meta) for text, meta in zip(stored["documents"], stored["metadatas"])]
        return fuse([self._store.similarity_search(query, k=k, filter={"session": session}), keyword_search(query, docs, k)], k)


@lru_cache
def get_store() -> DocumentStore:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    settings = get_settings()
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, api_key=SecretStr(settings.google_api_key)
    )
    return DocumentStore(embeddings, settings.data_dir, settings.chunk_size, settings.chunk_overlap)
