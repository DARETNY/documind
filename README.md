# DocuMind

Belgelerine soru sor, **sayfa numarasıyla kaynak gösteren** cevap al.
Uçtan uca, ölçülmüş, servise hazır bir RAG (Retrieval-Augmented Generation) sistemi.

> 🚧 Geliştirme aşamasında — yol haritasına bak.

## Hızlı başlangıç

```bash
ollama pull llama3.2 && ollama pull nomic-embed-text
docker compose up -d          # Qdrant → http://localhost:6333/dashboard
uv sync
cp .env.example .env
uv run documind ping
uv run documind ingest samples/nova_calisan_el_kitabi.pdf
uv run documind search "yıllık izin kaç gün?"
uv run documind eval          # 24 soruluk retrieval değerlendirmesi (hit@k, MRR)
uv run documind ui            # Streamlit arayüzü → http://localhost:8501
```

## Arayüz

`uv run documind ui` dört sekme açar:

- **Nasıl çalışır?** — RAG hattının şeması ve temel kavramlar
- **Belgeler** — PDF yükleme, chunk istatistikleri, chunk'ları tek tek inceleme
- **Arama** — sorunun adım adım işlenişi, tüm chunk'ların skor grafiği, vektörlerin 2B haritası (PCA)
- **Değerlendirme** — soru setiyle hit@1/3/5 ve MRR, başarısız soruların analizi

## Embedding modelini değiştirmek

Her model kendi Qdrant koleksiyonunu kullanır (`documind__<model>`), ön ekler modele göre
otomatik seçilir. Model değiştirmek için `reset` gerekmez:

```bash
ollama pull bge-m3
DOCUMIND_EMBED_MODEL=bge-m3 uv run documind ingest samples/nova_calisan_el_kitabi.pdf
DOCUMIND_EMBED_MODEL=bge-m3 uv run documind eval --label bge-m3-hibrit
```

## Değerlendirme

`evals/questions.jsonl`: örnek el kitabından 24 soru ve cevabın bulunduğu sayfa.
Her iyileştirme (chunking, embedding modeli, hibrit arama, rerank) bu setle ölçülür:

```bash
uv run documind eval --label baseline    # ölç ve evals/runs/ altına kaydet
uv run documind eval --compare           # tüm deneyleri yan yana gör
uv run documind eval --mode sparse --label bm25   # arama modunu tek seferlik değiştir
```

## Model değiştirmek

Kod tek bir OpenAI uyumlu istemci kullanır; sağlayıcı değiştirmek için sadece `.env`:
Ollama (yerel) ↔ OpenAI ↔ diğer uyumlu uç noktalar. Bkz. `.env.example`.

## Geliştirme

```bash
uv run pytest        # testler
uv run ruff check .  # lint
uv run ruff format . # format
```

## Yol haritası

- [x] 1. Proje iskeleti (config, structured logging, LLM istemcisi, testler)
- [x] 2. Belge alma: PDF → chunk + metadata
- [x] 3. Vektör DB: embedding + Qdrant
- [x] 4a. Hibrit arama (BM25 + vektör, RRF)
- [ ] 4b. Rerank
- [ ] 5. Kaynak gösteren cevap üretimi (structured output)
- [ ] 6. Değerlendirme: recall@k, faithfulness (LLM-as-judge)
- [ ] 7. FastAPI servisi + streaming
- [ ] 8. Gözlemlenebilirlik: latency / maliyet / trace
- [ ] 9. Docker + GitHub Actions CI
- [ ] 10. Agent (tool calling)
