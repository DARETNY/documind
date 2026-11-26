"""Vektör veritabanı (Qdrant): chunk'ları vektörleriyle saklar, en benzerlerini bulur.

Neden ayrı bir veritabanı? Milyonlarca vektör içinde "bu soruya en yakın 5 tanesi"ni
hepsine tek tek bakmadan bulmak için özel indeks (HNSW) gerekir. Qdrant bunu yapar,
ayrıca her vektörün yanında metadata (payload) saklar ve onunla filtreleme sağlar
(ör. "sadece politika.pdf içinde ara").

Benzerlik ölçüsü: kosinüs (iki vektör arasındaki açı). 1 = aynı yön, 0 = ilgisiz.
"""

import uuid

from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from documind.config import Settings, get_settings
from documind.ingest.models import Chunk


class SearchHit(BaseModel):
    chunk: Chunk
    score: float


def _point_id(chunk_id: str) -> str:
    # Qdrant id olarak UUID ister; chunk id'sinden deterministik UUID üretiriz.
    # Aynı chunk tekrar yüklenince aynı noktanın üzerine yazılır (upsert = idempotent).
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class VectorStore:
    def __init__(self, settings: Settings | None = None, client: QdrantClient | None = None):
        self.s = settings or get_settings()
        # ":memory:" → Docker'sız, bellek içi Qdrant (demo/test için)
        self.client = client or (
            QdrantClient(location=":memory:")
            if self.s.qdrant_url == ":memory:"
            else QdrantClient(url=self.s.qdrant_url)
        )
        self.collection = self.s.qdrant_collection

    def ensure_collection(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            existing = self.client.get_collection(self.collection).config.params.vectors.size
            if existing != dim:
                raise ValueError(
                    f"Koleksiyon {existing} boyutlu ama embedding {dim} boyutlu. "
                    "Embedding modelini değiştirdiysen koleksiyonu silip yeniden yükle."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        # Filtrelemede kullanacağımız alanlar için indeks: büyük veride hızlı filtre
        for field in ("doc_id", "source"):
            self.client.create_payload_index(self.collection, field, "keyword")

    def delete_document(self, doc_id: str) -> None:
        """Belgenin eski chunk'larını sil (belge güncellenince eski parçalar kalmasın)."""
        if not self.client.collection_exists(self.collection):
            return
        self.client.delete(
            self.collection,
            points_selector=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            ),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        assert len(chunks) == len(vectors), "her chunk için bir vektör olmalı"
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(id=_point_id(c.id), vector=v, payload=c.model_dump())
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )

    def search(
        self, query_vector: list[float], k: int | None = None, source: str | None = None
    ) -> list[SearchHit]:
        query_filter = (
            models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
            )
            if source
            else None
        )
        result = self.client.query_points(
            self.collection,
            query=query_vector,
            limit=k or self.s.top_k,
            query_filter=query_filter,
        )
        return [SearchHit(chunk=Chunk(**p.payload), score=p.score) for p in result.points]

    def all_points(self, with_vectors: bool = False) -> list[tuple[Chunk, list[float] | None]]:
        """Koleksiyondaki tüm chunk'lar (arayüzde listeleme ve görselleştirme için)."""
        if not self.client.collection_exists(self.collection):
            return []
        out, offset = [], None
        while True:  # scroll: büyük koleksiyonu sayfa sayfa okur
            points, offset = self.client.scroll(
                self.collection, limit=256, offset=offset, with_vectors=with_vectors
            )
            out += [(Chunk(**p.payload), p.vector if with_vectors else None) for p in points]
            if offset is None:
                return sorted(out, key=lambda x: (x[0].source, x[0].index))

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count
