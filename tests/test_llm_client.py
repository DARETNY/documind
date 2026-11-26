from types import SimpleNamespace
from unittest.mock import MagicMock

from documind.config import Settings
from documind.llm import LLMClient


def fake_openai(text="merhaba", inp=1000, out=500):
    """Gerçek API yerine aynı şekilde cevap dönen sahte istemci."""
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        model="test-model",
        usage=SimpleNamespace(prompt_tokens=inp, completion_tokens=out),
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
    )
    return client


def test_complete_returns_text_and_usage():
    llm = LLMClient(Settings(), client=fake_openai())
    r = llm.complete("selam", system="kısa cevap ver")

    assert r.text == "merhaba"
    assert (r.input_tokens, r.output_tokens) == (1000, 500)

    sent = llm._client.chat.completions.create.call_args.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": "kısa cevap ver"}
    assert sent[1]["role"] == "user"


def test_cost_is_computed_from_prices():
    s = Settings(price_in_per_mtok=3.0, price_out_per_mtok=15.0)
    r = LLMClient(s, client=fake_openai(inp=1_000_000, out=100_000)).complete("x")
    assert r.cost_usd == 3.0 + 1.5


def test_api_key_is_not_leaked_in_repr():
    s = Settings(llm_api_key="sk-gizli")
    assert "sk-gizli" not in repr(s)


def test_prefixes_follow_model():
    nomic = Settings(embed_model="nomic-embed-text")
    assert (nomic.doc_prefix, nomic.query_prefix) == ("search_document: ", "search_query: ")
    bge = Settings(embed_model="bge-m3:latest")
    assert (bge.doc_prefix, bge.query_prefix) == ("", "")
    unknown = Settings(embed_model="baska-model")
    assert unknown.query_prefix == ""
    manual = Settings(embed_model="bge-m3", embed_query_prefix="q: ")
    assert manual.query_prefix == "q: "  # elle verilen her zaman kazanır


def test_each_model_has_its_own_collection():
    assert Settings(embed_model="bge-m3:latest").qdrant_collection == "documind__bge-m3"
    assert (
        Settings(embed_model="nomic-embed-text").qdrant_collection == "documind__nomic-embed-text"
    )
