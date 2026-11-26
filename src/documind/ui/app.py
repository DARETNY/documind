"""DocuMind arayüzü (Streamlit).

Çalıştırma:  uv run documind ui     (veya: uv run streamlit run src/documind/ui/app.py)

Amaç sadece kullanmak değil, sistemin İÇİNİ GÖRMEK: bir soru vektöre nasıl dönüşüyor,
Qdrant hangi chunk'ları neden getiriyor, skorlar ne kadar ayrışıyor, sistem ne kadar başarılı.
"""

import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from documind.config import get_settings
from documind.evaluation import evaluate_retrieval, load_questions, load_runs, save_run
from documind.pipeline import ingest_file, search
from documind.retrieval import OpenAIEmbedder, VectorStore, bm25

st.set_page_config(page_title="DocuMind", page_icon="🧠", layout="wide")
s = get_settings()


# ---------- bileşenler (uygulama boyunca bir kez oluşturulur) ----------
@st.cache_resource
def components() -> tuple[OpenAIEmbedder, VectorStore]:
    return OpenAIEmbedder(), VectorStore()


embedder, store = components()


def check_services() -> tuple[bool, bool]:
    try:
        store.client.get_collections()
        qdrant_ok = True
    except Exception:
        qdrant_ok = False
    try:
        embedder.embed_query("test")
        ollama_ok = True
    except Exception:
        ollama_ok = False
    return qdrant_ok, ollama_ok


@st.cache_data(show_spinner=False)
def load_points(version: int):
    """Tüm chunk'lar + vektörleri. `version` değişince (yeni yükleme) önbellek yenilenir."""
    pts = store.all_points(with_vectors=True)
    chunks = [c for c, _ in pts]
    vectors = np.array([v for _, v in pts], dtype=np.float32) if pts else np.empty((0, 0))
    return chunks, vectors


st.session_state.setdefault("version", 0)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def pca_2d(x: np.ndarray, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """768 boyutu 2'ye indir (PCA): verideki en büyük 2 değişim yönüne izdüşüm."""
    mean = x.mean(axis=0)
    _, svals, vt = np.linalg.svd(x - mean, full_matrices=False)
    explained = float((svals[:2] ** 2).sum() / (svals**2).sum())
    return (x - mean) @ vt[:2].T, (extra - mean) @ vt[:2].T, explained


STOPWORDS = {
    "için",
    "kadar",
    "nasıl",
    "hangi",
    "nedir",
    "neler",
    "olan",
    "olarak",
    "gibi",
    "daha",
    "veya",
    "ancak",
    "bir",
    "kaç",
    "ile",
    "mıyım",
    "miyim",
    "gerekir",
    "gerekiyor",
}


def highlight(text: str, query: str) -> str:
    """Sorudaki anlamlı kelimeleri (kök eşleşmesiyle) metinde kalın yap."""
    text = re.sub(r"^(\d+)\.", r"\1\\.", text)  # "3. Masraflar" markdown listesi olmasın
    words = {w for w in re.findall(r"\w{4,}", query.lower()) if w not in STOPWORDS}
    for w in sorted(words, key=len, reverse=True):
        text = re.sub(rf"(?i)\b({re.escape(w[:5])}\w*)", r"**\1**", text)  # kök eşleşmesi
    return text


# ---------- kenar çubuğu ----------
with st.sidebar:
    st.title("🧠 DocuMind")
    st.caption("Kaynak gösteren belge asistanı")
    qdrant_ok, ollama_ok = check_services()
    st.markdown(f"{'🟢' if qdrant_ok else '🔴'} **Qdrant** `{s.qdrant_url}`")
    if not qdrant_ok:
        st.code("docker compose up -d", language="bash")
    st.markdown(f"{'🟢' if ollama_ok else '🔴'} **Ollama** `{s.llm_base_url}`")
    if not ollama_ok:
        st.code(f"ollama serve\nollama pull {s.embed_model}", language="bash")
    st.divider()
    st.markdown(f"**Embedding modeli:** `{s.embed_model}`")
    st.markdown(f"**Chunk:** {s.chunk_size} karakter, örtüşme {s.chunk_overlap}")
    st.markdown(
        f"**Koleksiyon:** `{s.qdrant_collection}` · {store.count() if qdrant_ok else '—'} chunk"
    )
    k = st.slider("Kaç sonuç getirilsin? (k)", 1, 10, s.top_k)
    modes = {"hybrid": "Hibrit (vektör + BM25, RRF)", "dense": "Vektör (anlamsal)",
             "sparse": "BM25 (kelime)"}  # fmt: skip
    mode = st.radio(
        "Arama modu",
        list(modes),
        index=list(modes).index(s.search_mode),
        format_func=modes.get,
    )

if not (qdrant_ok and ollama_ok):
    st.warning(
        "Servislerden biri çalışmıyor. Kenar çubuğundaki komutları çalıştırıp sayfayı yenile."
    )
    st.stop()

tab_how, tab_docs, tab_search, tab_eval = st.tabs(
    ["📚 Nasıl çalışır?", "📄 Belgeler", "🔎 Arama", "📊 Değerlendirme"]
)

# ---------- 1. Nasıl çalışır ----------
with tab_how:
    st.subheader("RAG hattı: iki aşama")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; graph [fontsize=18, fontname=Helvetica]; edge [fontsize=14];
          node [fontsize=16, shape=box, style="rounded,filled", fillcolor="#eef2ff"];
          subgraph cluster_i { label="1) Yükleme (bir kez)"; style=dashed;
            pdf [label="📄 PDF"]; load [label="Sayfalara ayır\\n+ temizle"];
            chunk [label="Chunk'la\\n(800 kar., örtüşmeli)"];
            emb1 [label="Embedding\\n(search_document:)"];
            pdf -> load -> chunk -> emb1; }
          qd [label="🗄️ Qdrant\\nvektör + metadata", fillcolor="#fef3c7"];
          emb1 -> qd;
          subgraph cluster_q { label="2) Soru (her seferinde)"; style=dashed;
            q [label="❓ Soru"]; emb2 [label="Embedding\\n(search_query:)"];
            q -> emb2; }
          emb2 -> qd [label="kosinüs\\nbenzerliği"];
          res [label="En yakın k chunk\\n(+ sayfa no)", fillcolor="#dcfce7"];
          qd -> res; llm [label="🤖 LLM cevabı\\n(5. adım)", style="rounded,dashed"]; res -> llm;
        }
        """
    )
    c1, c2, c3 = st.columns(3)
    c1.info(
        "**Embedding nedir?** Metni anlamını temsil eden sayı listesine (vektöre) çevirmek. "
        "Anlamca yakın metinler yakın vektörler üretir."
    )
    c2.info(
        "**Qdrant ne yapar?** Vektörleri metadata (kaynak, sayfa) ile saklar ve bir soru "
        "vektörüne en yakın olanları HNSW indeksiyle milisaniyede bulur."
    )
    c3.info(
        "**Kosinüs benzerliği:** iki vektör arasındaki açı. 1 = aynı yön, 0 = ilgisiz. "
        "Önemli olan mutlak skor değil, doğru chunk'ın diğerlerinden ne kadar AYRIŞTIĞI."
    )

# ---------- 2. Belgeler ----------
with tab_docs:
    up = st.file_uploader("Belge yükle", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if up and st.button("Yükle ve işle", type="primary"):
        for f in up:
            with tempfile.TemporaryDirectory() as d, st.spinner(f"{f.name} işleniyor…"):
                path = Path(d) / f.name
                path.write_bytes(f.getvalue())
                n = ingest_file(path, embedder, store)
            st.success(f"{f.name}: {n} chunk yüklendi")
        st.session_state.version += 1

    chunks, vectors = load_points(st.session_state.version)
    if not chunks:
        st.info(
            "Henüz belge yok. Örnek: `uv run documind ingest samples/nova_calisan_el_kitabi.pdf`"
        )
    else:
        df = pd.DataFrame([c.model_dump() | {"uzunluk": len(c.text)} for c in chunks])
        summary = df.groupby("source").agg(
            sayfa=("page", "nunique"), chunk=("id", "count"), ort_uzunluk=("uzunluk", "mean")
        )
        st.dataframe(summary.round(0), width="stretch")

        col1, col2 = st.columns(2)
        col1.plotly_chart(
            px.histogram(df, x="uzunluk", nbins=20, title="Chunk uzunlukları (karakter)"),
            width="stretch",
        )
        col2.plotly_chart(
            px.bar(
                df.groupby(["source", "page"]).size().reset_index(name="chunk"),
                x="page",
                y="chunk",
                color="source",
                title="Sayfa başına chunk sayısı",
            ),
            width="stretch",
        )

        src = st.selectbox("Chunk'larını incele", sorted(df.source.unique()))
        for c in [c for c in chunks if c.source == src]:
            with st.expander(f"s.{c.page} · #{c.index} · {len(c.text)} karakter"):
                st.write(c.text)
                st.caption(f"id: `{c.id}`")

# ---------- 3. Arama ----------
with tab_search:
    examples = [
        "Yıllık izin kaç gün?",
        "Otel için ne kadar harcayabilirim?",
        "Laptopum çalınırsa ne yapmalıyım?",
    ]
    ex_cols = st.columns(len(examples))
    for col, ex in zip(ex_cols, examples, strict=True):
        if col.button(ex, width="stretch"):
            st.session_state.query = ex
    query = st.text_input("Soru", key="query", placeholder="Belgelere bir soru sor…")

    chunks, vectors = load_points(st.session_state.version)
    if query and chunks:
        qvec = np.array(embedder.embed_query(query), dtype=np.float32)
        hits = search(query, embedder, store, k, mode)  # gerçek arama: Qdrant
        scores = normalize(vectors) @ normalize(qvec)  # grafik için: TÜM chunk'ların skoru
        hit_ids = {h.chunk.id for h in hits}
        # Her chunk'ın iki ayrı listedeki sırası (hibrit kararını açıklamak için)
        n = len(chunks)
        dense_rank = {
            h.chunk.id: i for i, h in enumerate(search(query, embedder, store, n, "dense"), 1)
        }
        bm25_hits = search(query, embedder, store, n, "sparse")
        bm25_rank = {h.chunk.id: i for i, h in enumerate(bm25_hits, 1)}

        st.markdown("#### Adım adım ne oldu?")
        a, b, c_, d = st.columns(4)
        a.markdown(f"**1. Soru**\n\n`{query}`")
        b.markdown(
            f"**2a. Vektör** ({len(qvec)} boyut)\n\n`{s.query_prefix or '(ön ek yok)'}…` → "
            f"`[{', '.join(f'{x:.2f}' for x in qvec[:3])}, …]`"
        )
        c_.markdown(
            "**2b. BM25 terimleri**\n\n"
            + (" ".join(f"`{t}`" for t in bm25.tokenize(query)) or "_(terim yok)_")
        )
        d.markdown(
            f"**3. Qdrant** · mod: `{mode}`\n\n"
            + {
                "dense": "Kosinüs benzerliği",
                "sparse": "BM25 (IDF × TF)",
                "hybrid": "İki listeyi RRF ile birleştir: Σ 1/(sabit + sıra)",
            }[mode]
            + f" → en iyi {k}"
        )

        st.markdown("#### Sonuçlar")
        for i, h in enumerate(hits, start=1):
            with st.container(border=True):
                left, right = st.columns([1, 5])
                left.metric(f"#{i} · s.{h.chunk.page}", f"{h.score:.3f}")
                left.caption(
                    f"vektör: #{dense_rank.get(h.chunk.id, '—')}  \n"
                    f"BM25: #{bm25_rank.get(h.chunk.id, '—')}"
                )
                right.markdown(highlight(h.chunk.text, query))
                right.caption(h.chunk.source)
        if mode == "hybrid":
            st.caption(
                "Hibrit skor (RRF) sıralardan hesaplanır, kosinüs gibi 0–1 arası bir benzerlik "
                "değildir. Sol taraftaki 'vektör #' ve 'BM25 #' her listenin kendi sırası."
            )

        st.markdown("#### İki arama aynı şeyi mi buluyor?")
        rdf = pd.DataFrame(
            [
                {
                    "chunk": f"s.{c.page} #{c.index}",
                    "vektör sırası": dense_rank.get(c.id, n),
                    "BM25 sırası": bm25_rank.get(c.id, n + 1),
                    "seçildi": "evet" if c.id in hit_ids else "hayır",
                    "metin": c.text[:100] + "…",
                }
                for c in chunks
            ]
        )
        fig = px.scatter(
            rdf,
            x="vektör sırası",
            y="BM25 sırası",
            color="seçildi",
            text="chunk",
            hover_data=["metin"],
            color_discrete_map={"evet": "#16a34a", "hayır": "#94a3b8"},
        )
        fig.update_traces(textposition="top center", marker={"size": 12})
        fig.update_xaxes(autorange="reversed", dtick=1)
        fig.update_yaxes(
            autorange="reversed",
            tickvals=list(range(1, n + 2)),
            ticktext=[str(i) for i in range(1, n + 1)] + ["eşleşme yok"],
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Sağ üst köşe = iki aramada da üst sıralarda. 'eşleşme yok' = soruyla hiç ortak "
            "kelimesi (kökü) olmayan chunk'lar: BM25 onları göremez, vektör araması görür. "
            "Köşegenden uzak noktalar iki yöntemin "
            "ANLAŞAMADIĞI chunk'lar; hibrit arama tam da bu durumlarda fark yaratır."
        )

        st.markdown("#### Vektör skorları: doğru chunk ne kadar ayrışıyor?")
        sdf = pd.DataFrame(
            {
                "chunk": [f"s.{c.page} #{c.index}" for c in chunks],
                "skor": scores,
                "durum": [f"ilk {k}" if c.id in hit_ids else "diğer" for c in chunks],
                "metin": [c.text[:120] + "…" for c in chunks],
            }
        ).sort_values("skor", ascending=False)
        fig = px.bar(
            sdf,
            x="chunk",
            y="skor",
            color="durum",
            hover_data=["metin"],
            color_discrete_map={f"ilk {k}": "#16a34a", "diğer": "#cbd5e1"},
        )
        fig.update_yaxes(range=[max(0, float(sdf.skor.min()) - 0.05), float(sdf.skor.max()) + 0.02])
        st.plotly_chart(fig, width="stretch")
        gap = float(sdf.skor.iloc[0] - sdf.skor.iloc[min(k, len(sdf) - 1)])
        st.caption(
            f"Birinci sonuç ile {k + 1}. sonuç arasındaki fark: **{gap:.3f}**. "
            "Fark küçükse model kararsız demektir; yanlış chunk kolayca öne geçebilir."
        )

        st.markdown(f"#### Vektör haritası ({len(qvec)} boyut → 2 boyut)")
        if len(chunks) >= 3:
            xy, qxy, explained = pca_2d(normalize(vectors), normalize(qvec)[None, :])
            mdf = pd.DataFrame(
                {
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "sayfa": [f"s.{c.page}" for c in chunks],
                    "metin": [c.text[:100] + "…" for c in chunks],
                    "boyut": [14 if c.id in hit_ids else 8 for c in chunks],
                }
            )
            fig = px.scatter(
                mdf,
                x="x",
                y="y",
                color="sayfa",
                hover_data=["metin"],
                size="boyut",
                size_max=14,
            )
            for h in hits:  # soru → bulunan chunk çizgileri
                j = next(i for i, c in enumerate(chunks) if c.id == h.chunk.id)
                fig.add_trace(
                    go.Scatter(
                        x=[qxy[0, 0], xy[j, 0]],
                        y=[qxy[0, 1], xy[j, 1]],
                        mode="lines",
                        line={"color": "#16a34a", "width": 1, "dash": "dot"},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=qxy[:, 0],
                    y=qxy[:, 1],
                    mode="markers+text",
                    text=["❓ soru"],
                    textposition="top center",
                    marker={"symbol": "star", "size": 20, "color": "#dc2626"},
                    name="soru",
                )
            )
            fig.update_layout(height=520, xaxis_title="", yaxis_title="")
            st.plotly_chart(fig, width="stretch")
            st.caption(
                f"Her nokta bir chunk, renk = sayfa. Aynı konudaki chunk'lar kümelenir. "
                f"Not: 2 boyut, bilginin sadece %{explained * 100:.0f}'ini gösterir; "
                "haritada uzak görünüp skoru yüksek olan chunk'lar olabilir (gerçek benzerlik "
                f"{len(qvec)} boyutta hesaplanır)."
            )

# ---------- 4. Değerlendirme ----------
with tab_eval:
    st.markdown(
        "Elle yazılmış soru seti (`evals/questions.jsonl`): her sorunun cevabının "
        "**hangi sayfada** olduğu biliniyor. Sistem doğru sayfayı kaçıncı sırada buluyor?"
    )
    with st.expander("Metrikler ne demek?"):
        st.markdown(
            "- **hit@k (recall@k):** doğru sayfanın ilk k sonuçta olduğu soruların oranı.\n"
            "- **MRR:** 1/sıra ortalaması (1. sırada → 1, 2. → 0.5, bulunamadı → 0). "
            "Doğru cevabın ne kadar üstte çıktığını tek sayıyla özetler.\n"
            "- Neden önemli? LLM sadece getirdiğimiz chunk'ları görür; doğru chunk gelmezse "
            "en iyi model bile doğru cevap veremez."
        )
    questions = load_questions()
    lcol, bcol = st.columns([3, 1])
    label = lcol.text_input(
        "Deney adı (boş bırakırsan kaydedilmez)", placeholder="ör. header-temizligi"
    )
    bcol.write("")
    if bcol.button(f"{len(questions)} soruyu çalıştır (k={k}, {mode})", type="primary"):
        with st.spinner("Değerlendiriliyor…"):
            st.session_state.report = evaluate_retrieval(questions, embedder, store, k, mode)
        if label:
            save_run(st.session_state.report, label, search_mode=mode)
            st.success(f"'{label}' kaydedildi")

    runs = load_runs()
    if runs:
        st.markdown("#### Deney geçmişi: hangi değişiklik ne kazandırdı?")
        hist = pd.DataFrame(
            [{"deney": r.label, "zaman": r.timestamp[5:16]} | r.summary for r in runs]
        )
        metric_cols = [c for c in hist.columns if c.startswith(("hit@", "mrr"))]
        st.plotly_chart(
            px.bar(
                hist.melt(id_vars=["deney"], value_vars=metric_cols, var_name="metrik"),
                x="metrik",
                y="value",
                color="deney",
                barmode="group",
                range_y=[0, 1],
            ),
            width="stretch",
        )
        with st.expander("Deneylerin ayarları"):
            st.dataframe(
                pd.DataFrame([{"deney": r.label} | r.settings for r in runs]),
                hide_index=True,
                width="stretch",
            )

    if rep := st.session_state.get("report"):
        cols = st.columns(len(rep.summary()) + 1)
        for col, (name, val) in zip(cols, rep.summary().items(), strict=False):
            col.metric(name, f"{val:.0%}" if name != "mrr" else f"{val:.2f}")
        cols[-1].metric("süre", f"{rep.seconds}s")

        rdf = pd.DataFrame(
            [
                {
                    "sonuç": "✅" if r.rank == 1 else ("🟡" if r.rank else "❌"),
                    "sıra": str(r.rank) if r.rank else "—",
                    "beklenen": f"s.{r.question.page}",
                    "getirilen sayfalar": " · ".join(f"s.{p}" for p, _ in r.retrieved),
                    "soru": r.question.question,
                }
                for r in rep.results
            ]
        )
        st.dataframe(rdf, width="stretch", hide_index=True)

        per_page = (
            pd.DataFrame(
                [{"sayfa": f"s.{r.question.page}", "ilk sırada": r.rank == 1} for r in rep.results]
            )
            .groupby("sayfa")["ilk sırada"]
            .mean()
            .reset_index()
        )
        st.plotly_chart(
            px.bar(per_page, x="sayfa", y="ilk sırada", title="Sayfaya göre hit@1", range_y=[0, 1]),
            width="stretch",
        )
        misses = [r for r in rep.results if r.rank != 1]
        if misses:
            st.markdown("**İncelenecek sorular** (doğru sayfa 1. sırada değil):")
            for r in misses:
                st.markdown(
                    f"- {r.question.question} → beklenen s.{r.question.page}, "
                    f"gelen: {', '.join(f's.{p} ({sc:.2f})' for p, sc in r.retrieved[:3])}"
                )
