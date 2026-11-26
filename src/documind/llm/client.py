"""LLM istemcisi: projenin geri kalanı modele SADECE buradan konuşur.

Neden kendi sarmalayıcımız?
- Sağlayıcı bağımsızlığı: OpenAI uyumlu API sayesinde aynı kod Ollama, OpenAI vb. ile çalışır.
- Gözlemlenebilirlik: her çağrının token, süre ve maliyetini tek yerde loglarız.
- Test edilebilirlik: testlerde gerçek modele gitmeden sahte bir istemci veririz.
"""

import time

import structlog
from openai import OpenAI
from pydantic import BaseModel

from documind.config import Settings, get_settings

log = structlog.get_logger()


class Message(BaseModel):
    role: str  # "system" | "user" | "assistant"
    content: str


class Completion(BaseModel):
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float


class LLMClient:
    def __init__(self, settings: Settings | None = None, client: OpenAI | None = None) -> None:
        self.s = settings or get_settings()
        # client parametresi testlerde sahte istemci vermek için (dependency injection)
        self._client = client or OpenAI(
            base_url=self.s.llm_base_url,
            api_key=self.s.llm_api_key.get_secret_value(),
            timeout=self.s.llm_timeout_s,
            max_retries=self.s.llm_max_retries,  # 429/5xx hatalarında otomatik tekrar dener
        )

    def complete(
        self,
        prompt: str,
        system: str | None = None,
        *,
        temperature: float | None = None,
        **extra,
    ) -> Completion:
        messages = [Message(role="system", content=system)] if system else []
        messages.append(Message(role="user", content=prompt))
        return self.chat(messages, temperature=temperature, **extra)

    def chat(
        self, messages: list[Message], *, temperature: float | None = None, **extra
    ) -> Completion:
        start = time.perf_counter()
        r = self._client.chat.completions.create(
            model=self.s.llm_model,
            messages=[m.model_dump() for m in messages],
            temperature=self.s.llm_temperature if temperature is None else temperature,
            max_tokens=self.s.llm_max_tokens,
            **extra,  # ör. response_format={"type": "json_object"}
        )
        latency = time.perf_counter() - start

        usage = r.usage
        inp = usage.prompt_tokens if usage else 0
        out = usage.completion_tokens if usage else 0
        result = Completion(
            text=r.choices[0].message.content or "",
            model=r.model,
            input_tokens=inp,
            output_tokens=out,
            latency_s=round(latency, 3),
            cost_usd=round(
                (inp * self.s.price_in_per_mtok + out * self.s.price_out_per_mtok) / 1e6, 6
            ),
        )
        log.info("llm_call", **result.model_dump(exclude={"text"}))
        return result
