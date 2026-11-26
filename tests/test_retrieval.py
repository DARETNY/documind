"""Qdrant'ın bellek içi modu (":memory:") sayesinde testler Docker'sız çalışır."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient, models

from documind.config import Settings
from documind.ingest import Chunk
from documind.pipeline import ingest_file, search
from documind.retrieval import OpenAIEmbedder, SchemaError, VectorStore, bm25

TOPICS = ["izin", "masraf", "güvenlik"]


class FakeEmbedder:
    """Gerçek model yerine: her konu bir eksen. 'izin' geçen metin [1,0,0]'a yakın düşer."""

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        return [t.count(w) + 0.01 for w in TOPICS]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def store():
    return VectorStore(Settings(), client=QdrantClient(":memory:"))


def chunk(i: int, text: str, source="a.txt", doc_id="d1") -> Chunk:
    return Chunk(id=f"{doc_id}:1:{i}", doc_id=doc_id, source=source, page=1, index=i, text=text)


def load_chunks(store, chunks):
    texts = [c.text for c in chunks]
    store.ensure_collection(dim=3)
    store.upsert(
        chunks, FakeEmbedder().embed_documents(texts), [bm25.encode_document(t) for t in texts]
    )


def run(store, query, mode, k=5, source=None):
    emb = FakeEmbedder()
    return store.search(
        dense=emb.embed_query(query), sparse=bm25.encode_query(query), k=k, mode=mode, source=source
    )


# ---------- dense ----------


def test_dense_returns_most_similar_first(store):
    load_chunks(
        store, [chunk(0, "yıllık izin 20 gün"), chunk(1, "masraf limiti"), chunk(2, "güvenlik 2FA")]
    )
    hits = run(store, "masraf ne zaman ödenir", "dense", k=2)
    assert hits[0].chunk.text == "masraf limiti"
    assert hits[0].score > hits[1].score


def test_filter_by_source(store):
    load_chunks(
        store, [chunk(0, "izin", source="a.txt"), chunk(1, "izin izin", "b.txt", doc_id="d2")]
    )
    for mode in ("dense", "sparse", "hybrid"):
        assert [h.chunk.source for h in run(store, "izin", mode, source="a.txt")] == ["a.txt"]


# ---------- BM25 ----------


def test_tokenize_turkish():
    assert bm25.tokenize("İSTANBUL ve IŞIK") == ["istan", "ışık"]  # Türkçe küçük harf, stopword
    assert bm25.tokenize("10.000 TL") == ["10000", "tl"]  # sayı bölünmez
    assert bm25.tokenize("izinler izinleri") == ["izinl", "izinl"]  # kaba kök (ilk 5 harf)


def test_bm25_finds_exact_term_dense_misses(store):
    # FakeEmbedder "2FA"yı bilmez (konu eksenlerinde yok); BM25 kelime eşleşmesiyle bulur
    load_chunks(
        store,
        [chunk(0, "izin kuralları"), chunk(1, "hesaplarda 2FA zorunlu"), chunk(2, "masraf")],
    )
    assert run(store, "2FA nedir", "sparse", k=1)[0].chunk.text == "hesaplarda 2FA zorunlu"


def test_bm25_rare_terms_weigh_more(store):
    # "harcırah" tek chunk'ta (nadir, yüksek IDF), "gün" hepsinde (sık, düşük IDF)
    load_chunks(
        store,
        [
            chunk(0, "izin 20 gün gün"),
            chunk(1, "masraf 30 gün"),
            chunk(2, "yemek harcırahı 750 TL gün"),
        ],
    )
    assert run(store, "harcırah kaç gün", "sparse", k=1)[0].chunk.index == 2


def test_hybrid_combines_both(store):
    load_chunks(
        store,
        [chunk(0, "izin politikası"), chunk(1, "2FA zorunlu güvenlik"), chunk(2, "masraf")],
    )
    hits = run(store, "güvenlik için 2FA", "hybrid", k=3)
    assert hits[0].chunk.index == 1  # hem anlamda hem kelimede 1. → RRF'de açık ara 1.
    assert hits[0].score > hits[1].score


# ---------- şema ve pipeline ----------


def test_dimension_mismatch_is_caught(store):
    store.ensure_collection(dim=3)
    with pytest.raises(SchemaError, match="boyutlu"):
        store.ensure_collection(dim=768)


def test_old_schema_is_caught(store):
    store.client.create_collection(
        store.collection, vectors_config=models.VectorParams(size=3, distance="Cosine")
    )
    with pytest.raises(SchemaError, match="reset"):
        store.ensure_collection(dim=3)


def test_reingest_does_not_duplicate(tmp_path, store):
    f = tmp_path / "politika.txt"
    f.write_text("Yıllık izin 20 gündür.\n\nMasraflar 30 günde ödenir.")
    emb = FakeEmbedder()

    n = ingest_file(f, emb, store)
    ingest_file(f, emb, store)  # aynı dosya ikinci kez
    assert store.count() == n

    for mode in ("dense", "sparse", "hybrid"):
        hit = search("izin kaç gün", emb, store, k=1, mode=mode)[0]
        assert hit.chunk.source == "politika.txt" and "izin" in hit.chunk.text


def test_embedder_adds_prefixes_and_batches():
    client = MagicMock()
    client.embeddings.create.side_effect = lambda model, input: SimpleNamespace(
        data=[SimpleNamespace(index=i, embedding=[float(i)]) for i in range(len(input))]
    )
    emb = OpenAIEmbedder(Settings(embed_batch_size=2), client=client)

    vecs = emb.embed_documents(["a", "b", "c"])
    assert len(vecs) == 3
    assert client.embeddings.create.call_count == 2  # 3 metin, batch=2 → 2 istek
    first_batch = client.embeddings.create.call_args_list[0].kwargs["input"]
    assert first_batch == ["search_document: a", "search_document: b"]

    emb.embed_query("soru")
    assert client.embeddings.create.call_args.kwargs["input"] == ["search_query: soru"]
