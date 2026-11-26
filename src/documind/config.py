"""Tüm ayarlar tek yerde.

Değerler sırayla: ortam değişkeni > .env dosyası > buradaki varsayılan.
Kodda asla URL/anahtar/model adı yazmayız; hep `settings` üzerinden okuruz.
Böylece Ollama'dan OpenAI/Claude'a geçmek sadece .env değişikliğidir.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DOCUMIND_", extra="ignore")

    # LLM (OpenAI uyumlu herhangi bir uç nokta: Ollama, OpenAI, vLLM, Anthropic uyumlu katman...)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")  # SecretStr: loglarda '**********' görünür
    llm_model: str = "llama3.2"
    llm_temperature: float = Field(0.0, ge=0, le=2)
    llm_max_tokens: int = 1024
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3

    # Maliyet takibi (1M token başına USD). Ollama'da 0.
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0

    # Ingestion
    chunk_size: int = 800  # karakter (~200 token)
    chunk_overlap: int = 120
    strip_headers: bool = True  # tekrar eden üst/alt bilgileri at (False: eski davranış)

    # Embedding (aynı OpenAI uyumlu uç nokta)
    embed_model: str = "nomic-embed-text"
    embed_batch_size: int = 32
    # Bazı modeller belge ve sorgu için farklı ön ek ister (nomic: "search_document: " ...).
    # Böylece model "bu bir soru, buna cevap olacak metni bul" ayrımını öğrenmiş olur.
    embed_doc_prefix: str = "search_document: "
    embed_query_prefix: str = "search_query: "

    # Vektör veritabanı
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documind"
    top_k: int = 5
    search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"

    log_level: str = "INFO"
    log_json: bool = False  # geliştirmede okunaklı, prod'da JSON


@lru_cache
def get_settings() -> Settings:
    """Tek bir Settings örneği. Testlerde get_settings.cache_clear() ile sıfırlanır."""
    return Settings()
