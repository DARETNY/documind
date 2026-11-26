"""Uçtan uca işlemler: CLI ve (7. adımda) API bu fonksiyonları çağırır.

Bileşenler dışarıdan verilir (dependency injection): testlerde sahte embedder
ve bellek içi Qdrant, gerçekte Ollama ve Docker'daki Qdrant.
"""

from pathlib import Path

import structlog

from documind.config import get_settings
from documind.ingest import chunk_document, load
from documind.retrieval import Embedder, SearchHit, VectorStore

log = structlog.get_logger()


def ingest_file(path: str | Path, embedder: Embedder, store: VectorStore) -> int:
    s = get_settings()
    doc = load(path, strip_headers=s.strip_headers)
    chunks = chunk_document(doc, s.chunk_size, s.chunk_overlap)
    if not chunks:
        log.warning("no_text", source=doc.source, hint="Taranmış PDF olabilir (OCR gerekir)")
        return 0

    vectors = embedder.embed_documents([c.text for c in chunks])
    store.ensure_collection(dim=len(vectors[0]))
    store.delete_document(doc.id)  # aynı belgenin eski sürümünü temizle
    store.upsert(chunks, vectors)
    log.info("ingested", source=doc.source, doc_id=doc.id, pages=len(doc.pages), chunks=len(chunks))
    return len(chunks)


def search(
    query: str, embedder: Embedder, store: VectorStore, k: int | None = None
) -> list[SearchHit]:
    return store.search(embedder.embed_query(query), k)
