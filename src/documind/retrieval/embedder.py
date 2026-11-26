"""Embedding: metni, anlamını temsil eden bir sayı vektörüne çevirir.

Anlamca yakın metinlerin vektörleri uzayda birbirine yakın düşer:
"yıllık izin kaç gün?" sorusu ile "yılda 20 iş günü izin" cümlesi, ortak kelimeleri
az olsa da yakın vektörler üretir. Anlamsal (semantic) arama bunun üzerine kurulu.

Önemli kural: belgeleri ve soruları AYNI modelle embed etmelisin. Model değişirse
tüm belgeler yeniden embed edilmeli (vektör uzayları birbirine çevrilemez).
"""

from typing import Protocol

import structlog
from openai import OpenAI

from documind.config import Settings, get_settings

log = structlog.get_logger()


class Embedder(Protocol):
    """Herhangi bir embedder bu iki metodu sağlamalı. Testlerde sahtesini veririz."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class OpenAIEmbedder:
    def __init__(self, settings: Settings | None = None, client: OpenAI | None = None) -> None:
        self.s = settings or get_settings()
        self._client = client or OpenAI(
            base_url=self.s.llm_base_url,
            api_key=self.s.llm_api_key.get_secret_value(),
            timeout=self.s.llm_timeout_s,
            max_retries=self.s.llm_max_retries,
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        # Toplu (batch) istek: 100 metni tek tek göndermek, 4 istekte göndermekten çok yavaş
        for i in range(0, len(texts), self.s.embed_batch_size):
            batch = texts[i : i + self.s.embed_batch_size]
            r = self._client.embeddings.create(model=self.s.embed_model, input=batch)
            vectors.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
        log.debug("embedded", count=len(texts), model=self.s.embed_model)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.s.embed_doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.s.embed_query_prefix + text])[0]
