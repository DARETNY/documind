"""Vektör veritabanı (Qdrant): chunk'ları vektörleriyle saklar, en benzerlerini bulur.

Neden ayrı bir veritabanı? Milyonlarca vektör içinde "bu soruya en yakın 5 tanesi"ni
hepsine tek tek bakmadan bulmak için özel indeks (HNSW) gerekir. Qdrant bunu yapar,
ayrıca her vektörün yanında metadata (payload) saklar ve onunla filtreleme sağlar
(ör. "sadece politika.pdf içinde ara").

Her chunk için İKİ vektör saklıyoruz (named vectors):
- "dense": embedding modelinden gelen anlam vektörü (kosinüs benzerliği)
- "bm25":  kelime tabanlı sparse vektör (BM25, IDF'i Qdrant hesaplar)

Arama modları:
- dense:  sadece anlamsal arama
- sparse: sadece BM25
- hybrid: ikisini ayrı ayrı çalıştır, sonuç listelerini RRF ile birleştir.
  RRF (Reciprocal Rank Fusion) skorlara değil SIRALARA bakar: skor = Σ 1 / (sabit + sıra).
  Neden? Kosinüs (0–1) ile BM25 (0–∞) skorları farklı ölçeklerde; toplanamazlar.
  Ama "iki listede de üst sıralarda olan chunk iyidir" fikri ölçekten bağımsızdır.
"""

import uuid
from typing import Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from documind.config import Settings, get_settings
from documind.ingest.models import Chunk

SearchMode = Literal["dense", "sparse", "hybrid"]
DENSE, SPARSE = "dense", "bm25"


class SearchHit(BaseModel):
    chunk: Chunk
    score: float


class SchemaError(RuntimeError):
    pass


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

    # ---------- şema ----------
    def ensure_collection(self, dim: int) -> None:
        if self.client.collection_exists(self.collection):
            vectors = self.client.get_collection(self.collection).config.params.vectors
            if not isinstance(vectors, dict) or DENSE not in vectors:
                raise SchemaError(
                    "Koleksiyon eski şemada (hibrit arama öncesi). "
                    "Sıfırla ve yeniden yükle: documind reset && documind ingest <dosyalar>"
                )
            if vectors[DENSE].size != dim:
                raise SchemaError(
                    f"Koleksiyon {vectors[DENSE].size} boyutlu ama embedding {dim} boyutlu. "
                    "Embedding modelini değiştirdiysen: documind reset && documind ingest ..."
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        # Filtrelemede kullanacağımız alanlar için indeks: büyük veride hızlı filtre
        for field in ("doc_id", "source"):
            self.client.create_payload_index(self.collection, field, "keyword")

    def reset(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)

    # ---------- yazma ----------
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

    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[models.SparseVector],
    ) -> None:
        assert len(chunks) == len(dense) == len(sparse), "her chunk için bir vektör olmalı"
        self.client.upsert(
            self.collection,
            points=[
                models.PointStruct(
                    id=_point_id(c.id), vector={DENSE: d, SPARSE: s}, payload=c.model_dump()
                )
                for c, d, s in zip(chunks, dense, sparse, strict=True)
            ],
        )

    # ---------- okuma ----------
    @staticmethod
    def _filter(source: str | None) -> models.Filter | None:
        if not source:
            return None
        return models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )

    def search(
        self,
        dense: list[float] | None = None,
        sparse: models.SparseVector | None = None,
        k: int | None = None,
        mode: SearchMode = "hybrid",
        source: str | None = None,
    ) -> list[SearchHit]:
        k = k or self.s.top_k
        flt = self._filter(source)
        if mode == "dense":
            r = self.client.query_points(
                self.collection, query=dense, using=DENSE, limit=k, query_filter=flt
            )
        elif mode == "sparse":
            r = self.client.query_points(
                self.collection, query=sparse, using=SPARSE, limit=k, query_filter=flt
            )
        else:
            # Her iki aramadan daha geniş bir aday havuzu al, RRF ile birleştirip ilk k'yı seç
            pool = max(k * 4, 20)
            r = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using=DENSE, limit=pool, filter=flt),
                    models.Prefetch(query=sparse, using=SPARSE, limit=pool, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=k,
            )
        return [SearchHit(chunk=Chunk(**p.payload), score=p.score) for p in r.points]

    def all_points(self, with_vectors: bool = False) -> list[tuple[Chunk, list[float] | None]]:
        """Koleksiyondaki tüm chunk'lar ve dense vektörleri (arayüzde görselleştirme için)."""
        if not self.client.collection_exists(self.collection):
            return []
        out, offset = [], None
        while True:  # scroll: büyük koleksiyonu sayfa sayfa okur
            points, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                with_vectors=[DENSE] if with_vectors else False,
            )
            out += [(Chunk(**p.payload), p.vector[DENSE] if with_vectors else None) for p in points]
            if offset is None:
                return sorted(out, key=lambda x: (x[0].source, x[0].index))

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count
