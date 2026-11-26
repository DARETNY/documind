"""Tüm ayarlar tek yerde.

Değerler sırayla: ortam değişkeni > .env dosyası > buradaki varsayılan.
Kodda asla URL/anahtar/model adı yazmayız; hep `settings` üzerinden okuruz.
Böylece Ollama'dan OpenAI/Claude'a geçmek sadece .env değişikliğidir.
"""

import re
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
    # Bazı modeller belge ve sorgu için farklı ön ek ister (nomic: "search_document: " ...),
    # bazıları hiç istemez (bge-m3). None → modele göre otomatik (KNOWN_PREFIXES).
    # Yanlış ön ek hata vermez, sadece kaliteyi sessizce düşürür; bu yüzden otomatik.
    embed_doc_prefix: str | None = None
    embed_query_prefix: str | None = None

    # Vektör veritabanı
    qdrant_url: str = "http://localhost:6333"
    # Her embedding modeli kendi koleksiyonunu kullanır: documind__bge-m3 ...
    # Vektör uzayları farklı olduğu için karıştırılamazlar; ayrı tutmak A/B testini kolaylaştırır.
    qdrant_collection_prefix: str = "documind"
    top_k: int = 5
    search_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"

    log_level: str = "INFO"
    log_json: bool = False  # geliştirmede okunaklı, prod'da JSON

    @property
    def qdrant_collection(self) -> str:
        model = re.sub(r"[^a-zA-Z0-9_-]", "-", self.embed_model.split(":")[0])
        return f"{self.qdrant_collection_prefix}__{model}"

    @property
    def doc_prefix(self) -> str:
        return self._prefixes()[0] if self.embed_doc_prefix is None else self.embed_doc_prefix

    @property
    def query_prefix(self) -> str:
        return self._prefixes()[1] if self.embed_query_prefix is None else self.embed_query_prefix

    def _prefixes(self) -> tuple[str, str]:
        for name, prefixes in KNOWN_PREFIXES.items():
            if self.embed_model.startswith(name):
                return prefixes
        return ("", "")


# Modelin eğitildiği ön ekler (model kartlarından). Listede olmayan model: ön ek yok.
KNOWN_PREFIXES = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
    "bge-m3": ("", ""),
}


@lru_cache
def get_settings() -> Settings:
    """Tek bir Settings örneği. Testlerde get_settings.cache_clear() ile sıfırlanır."""
    return Settings()
