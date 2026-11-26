"""Uçtan uca işlemler: CLI, arayüz ve (7. adımda) API bu fonksiyonları çağırır.

Bileşenler dışarıdan verilir (dependency injection): testlerde sahte embedder
ve bellek içi Qdrant, gerçekte Ollama ve Docker'daki Qdrant.
"""

from pathlib import Path

import structlog

from documind.config import get_settings
from documind.ingest import chunk_document, load
from documind.retrieval import Embedder, SearchHit, VectorStore, bm25
from documind.retrieval.store import SearchMode

log = structlog.get_logger()


def ingest_file(path: str | Path, embedder: Embedder, store: VectorStore) -> int:
    s = get_settings()
    doc = load(path, strip_headers=s.strip_headers)
    chunks = chunk_document(doc, s.chunk_size, s.chunk_overlap)
    if not chunks:
        log.warning("no_text", source=doc.source, hint="Taranmış PDF olabilir (OCR gerekir)")
        return 0

    texts = [c.text for c in chunks]
    dense = embedder.embed_documents(texts)
    sparse = [bm25.encode_document(t) for t in texts]
    store.ensure_collection(dim=len(dense[0]))
    store.delete_document(doc.id)  # aynı belgenin eski sürümünü temizle
    store.upsert(chunks, dense, sparse)
    log.info("ingested", source=doc.source, doc_id=doc.id, pages=len(doc.pages), chunks=len(chunks))
    return len(chunks)


def search(
    query: str,
    embedder: Embedder,
    store: VectorStore,
    k: int | None = None,
    mode: SearchMode | None = None,
) -> list[SearchHit]:
    mode = mode or get_settings().search_mode
    dense = embedder.embed_query(query) if mode != "sparse" else None
    sparse = bm25.encode_query(query) if mode != "dense" else None
    return store.search(dense=dense, sparse=sparse, k=k, mode=mode)
