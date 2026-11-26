"""Retrieval değerlendirmesi: "doğru bilgi, ilk k sonucun içinde mi?"

Neden önce retrieval'ı ölçüyoruz? RAG'de LLM sadece ona verdiğimiz chunk'ları görür.
Doğru chunk bulunamadıysa en iyi model bile doğru cevap veremez (ya da uydurur).
Bu yüzden zincirin ilk halkasını ayrı ölçeriz.

Metrikler (soru başına "doğru sayfa kaçıncı sırada çıktı?" bilgisinden hesaplanır):
- hit@k (recall@k): doğru sayfa ilk k sonuçta olan soruların oranı. hit@3 = 0.80 →
  soruların %80'inde doğru sayfa ilk 3 sonuçta.
- MRR (Mean Reciprocal Rank): 1/sıra ortalaması. 1. sırada → 1, 2. → 0.5, 3. → 0.33,
  bulunamadı → 0. Tek sayıyla "doğru cevap ne kadar üstte?" sorusunu özetler.
"""

import json
import time
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from documind.config import Settings, get_settings
from documind.pipeline import search
from documind.retrieval import Embedder, SearchMode, VectorStore


class EvalQuestion(BaseModel):
    id: str
    question: str
    source: str
    page: int
    answer: str = ""


class QuestionResult(BaseModel):
    question: EvalQuestion
    rank: int | None  # doğru sayfanın ilk geçtiği sıra (1'den başlar); yoksa None
    retrieved: list[tuple[int, float]]  # (sayfa, skor) — hata analizi için


class EvalReport(BaseModel):
    k: int
    results: list[QuestionResult]
    seconds: float

    def hit_at(self, n: int) -> float:
        return sum(r.rank is not None and r.rank <= n for r in self.results) / len(self.results)

    @property
    def mrr(self) -> float:
        return sum(1 / r.rank for r in self.results if r.rank) / len(self.results)

    def summary(self) -> dict[str, float]:
        out = {f"hit@{n}": round(self.hit_at(n), 3) for n in (1, 3, 5) if n <= self.k}
        out["mrr"] = round(self.mrr, 3)
        return out


def load_questions(path: str | Path = "evals/questions.jsonl") -> list[EvalQuestion]:
    """JSONL: her satır tek başına geçerli bir JSON nesnesi (çok satırlı JSON değil)."""
    questions = []
    for no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            questions.append(EvalQuestion(**json.loads(line)))
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            raise ValueError(
                f"{path}, satır {no}: geçersiz soru ({e}).\n"
                "JSONL'de her satır tek parça JSON olmalı. Repodaki hali için: "
                f"git checkout -- {path}"
            ) from e
    return questions


def evaluate_retrieval(
    questions: list[EvalQuestion],
    embedder: Embedder,
    store: VectorStore,
    k: int = 5,
    mode: SearchMode | None = None,
) -> EvalReport:
    start = time.perf_counter()
    results = []
    for q in questions:
        hits = search(q.question, embedder, store, k, mode)
        rank = next(
            (
                i
                for i, h in enumerate(hits, start=1)
                if h.chunk.source == q.source and h.chunk.page == q.page
            ),
            None,
        )
        results.append(
            QuestionResult(
                question=q, rank=rank, retrieved=[(h.chunk.page, round(h.score, 4)) for h in hits]
            )
        )
    return EvalReport(k=k, results=results, seconds=round(time.perf_counter() - start, 2))


# ---------- deney kaydı: her çalıştırmayı sakla, sonra karşılaştır ----------

RUNS_DIR = Path("evals/runs")
# Sonucu etkileyen ayarlar: bir deneyin "neyle" yapıldığını kaydetmezsek rakamın anlamı kalmaz
TRACKED_SETTINGS = [
    "embed_model",
    "chunk_size",
    "chunk_overlap",
    "strip_headers",
    "search_mode",
    "top_k",
]


class EvalRun(BaseModel):
    label: str
    timestamp: str
    settings: dict
    summary: dict[str, float]
    ranks: dict[str, int | None]  # soru id → sıra


def save_run(report: EvalReport, label: str, settings: Settings | None = None, **overrides) -> Path:
    """`overrides`: komut satırından değiştirilen ayarlar (ör. mode="sparse")."""
    s = settings or get_settings()
    run = EvalRun(
        label=label,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        settings={k: getattr(s, k) for k in TRACKED_SETTINGS}
        | {k: v for k, v in overrides.items() if v is not None},
        summary=report.summary(),
        ranks={r.question.id: r.rank for r in report.results},
    )
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label.lower())
    path = RUNS_DIR / f"{run.timestamp.replace(':', '')}_{safe}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_runs(directory: Path = RUNS_DIR) -> list[EvalRun]:
    return [
        EvalRun.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(directory.glob("*.json"))
    ]
