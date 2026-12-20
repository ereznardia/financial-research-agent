"""Hybrid search over the filing: Chroma vectors plus BM25 keywords."""

import hashlib
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from utils.chunker import Chunk
from utils.llm import GeminiClient, LLMError

logger = logging.getLogger(__name__)

_CANDIDATES = 30
_RRF_K = 60       # standard constant for reciprocal rank fusion
_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from has have how in is it its of on or "
    "that the their they this to was were what when which who why will with apple company s".split())


class Embedder(Protocol):
    """Anything that can turn text into vectors."""

    name: str

    def documents(self, chunks: Sequence[Chunk]) -> list[list[float]]: ...

    def query(self, text: str) -> list[float]: ...


class GeminiEmbedder:
    def __init__(self, client: GeminiClient, model: str) -> None:
        self.name = model
        self._client = client

    def documents(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        return self._client.embed_documents([(c.location.path, c.text) for c in chunks])

    def query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


class LocalEmbedder:
    """all-MiniLM-L6-v2 on this computer: free, but reads only ~256 tokens of a chunk."""

    name = "all-MiniLM-L6-v2"

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        self._embed = DefaultEmbeddingFunction()

    def documents(self, chunks: Sequence[Chunk]) -> list[list[float]]:
        return [v.tolist() for v in self._embed([c.searchable_text for c in chunks])]

    def query(self, text: str) -> list[float]:
        return self._embed([text])[0].tolist()


def tokenize(text: str) -> list[str]:
    """Words for BM25. Numbers such as 45,765 stay whole; plurals are folded."""
    words = re.findall(r"\d[\d,.]*\d|\w+", text.lower().replace("r&d", "research development"))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in _STOPWORDS]


class FilingIndex:
    """Searches chunks by meaning and by keyword, and merges both rankings."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, index_dir: Path | None) -> None:
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self._embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.searchable_text) for c in chunks])
        options = ChromaSettings(anonymized_telemetry=False)
        self._db = (chromadb.PersistentClient(str(index_dir), settings=options) if index_dir
                    else chromadb.EphemeralClient(settings=options))
        self._collection = self._open_collection()

    def _open_collection(self) -> chromadb.Collection:
        # The name is a fingerprint of the content and the model, so changing
        # either one builds a new index instead of reusing a stale one.
        digest = hashlib.sha256(self._embedder.name.encode())
        for chunk in self.chunks:
            digest.update(chunk.searchable_text.encode())
        collection = self._db.get_or_create_collection(
            f"filing-{digest.hexdigest()[:24]}", embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}})
        if collection.count() == len(self.chunks):
            return collection

        logger.info("Building the index: embedding %d chunks with %s",
                    len(self.chunks), self._embedder.name)
        collection.upsert(
            ids=[c.id for c in self.chunks],
            embeddings=self._embedder.documents(self.chunks),
            documents=[c.text for c in self.chunks],
            metadatas=[{
                "section": c.location.section, "part": c.location.part,
                "heading": c.location.heading, "pages": c.pages,
                "type": "table" if c.is_table else "text",
            } for c in self.chunks])
        return collection

    def search(self, query: str, limit: int, section: str = "",
               within: Sequence[Chunk] | None = None) -> list[Chunk]:
        """Best chunks for a query, optionally only in "Item 7", "Note 8" or `within`."""
        allowed = {c.id for c in (within if within is not None else self.in_section(section))}
        if not allowed:
            return []
        keyword = self._keyword_ranking(query, allowed)
        meaning = self._vector_ranking(query, allowed)
        scores: dict[str, float] = {}
        for ranking in (keyword, meaning):
            for rank, chunk_id in enumerate(ranking):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (_RRF_K + rank)
        best = sorted(scores, key=lambda chunk_id: -scores[chunk_id])[:limit]
        return [self.by_id[chunk_id] for chunk_id in best]

    def in_section(self, section: str) -> list[Chunk]:
        """Chunks of an Item or Note, e.g. "Item 1A" or "Note 8". Empty means all."""
        wanted = section.strip().lower()
        if not wanted:
            return self.chunks
        return [c for c in self.chunks
                if wanted in (c.location.section.lower(), c.location.part.lower())]

    def resolve_reference(self, reference: str) -> list[Chunk]:
        """Chunks that "Note 8", "Item 1A" or an internal "#link" points to."""
        if reference.startswith("#"):
            return [c for c in self.chunks if c.section_anchor == reference[1:]]
        return self.in_section(reference)

    def _keyword_ranking(self, query: str, allowed: set[str]) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(zip(scores, self.chunks), key=lambda pair: -pair[0])
        return [c.id for score, c in ranked if score > 0 and c.id in allowed][:_CANDIDATES]

    def _vector_ranking(self, query: str, allowed: set[str]) -> list[str]:
        try:
            vector = self._embedder.query(query)
        except LLMError as error:
            logger.warning("Vector search is unavailable, using keywords only: %s", error)
            return []
        result = self._collection.query(
            query_embeddings=[vector], n_results=min(_CANDIDATES, len(allowed)),
            ids=None if len(allowed) == len(self.chunks) else sorted(allowed), include=[])
        return result["ids"][0]
