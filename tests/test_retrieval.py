"""Qdrant'ın bellek içi modu (":memory:") sayesinde testler Docker'sız çalışır."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient

from documind.config import Settings
from documind.ingest import Chunk
from documind.pipeline import ingest_file, search
from documind.retrieval import OpenAIEmbedder, VectorStore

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


def test_search_returns_most_similar_first(store):
    chunks = [chunk(0, "yıllık izin 20 gün"), chunk(1, "masraf limiti"), chunk(2, "güvenlik 2FA")]
    store.ensure_collection(dim=3)
    store.upsert(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]))

    hits = store.search(FakeEmbedder().embed_query("masraf ne zaman ödenir"), k=2)
    assert hits[0].chunk.text == "masraf limiti"
    assert hits[0].score > hits[1].score


def test_filter_by_source(store):
    chunks = [chunk(0, "izin", source="a.txt"), chunk(1, "izin izin", source="b.txt", doc_id="d2")]
    store.ensure_collection(dim=3)
    store.upsert(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]))
    hits = store.search(FakeEmbedder().embed_query("izin"), source="a.txt")
    assert [h.chunk.source for h in hits] == ["a.txt"]


def test_dimension_mismatch_is_caught(store):
    store.ensure_collection(dim=3)
    with pytest.raises(ValueError, match="boyutlu"):
        store.ensure_collection(dim=768)


def test_reingest_does_not_duplicate(tmp_path, store):
    f = tmp_path / "politika.txt"
    f.write_text("Yıllık izin 20 gündür.\n\nMasraflar 30 günde ödenir.")
    emb = FakeEmbedder()

    n = ingest_file(f, emb, store)
    ingest_file(f, emb, store)  # aynı dosya ikinci kez
    assert store.count() == n

    hit = search("izin kaç gün", emb, store, k=1)[0]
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
