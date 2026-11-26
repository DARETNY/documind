"""Komut satırı.

documind ping                      # LLM bağlantısını test et
documind ingest belge.pdf [...]    # chunk'la, embed et, Qdrant'a yükle
documind search "soru" [-k 5]      # anlamsal arama
"""

import argparse
import sys


def cmd_ping(args) -> None:
    from documind.llm import LLMClient

    try:
        print(LLMClient().complete(args.prompt).text)
    except Exception as e:  # kullanıcıya anlaşılır hata, stack trace değil
        sys.exit(f"LLM'e ulaşılamadı: {e}\nOllama çalışıyor mu? `ollama serve`")


def _components():
    from documind.retrieval import OpenAIEmbedder, VectorStore

    return OpenAIEmbedder(), VectorStore()


def cmd_ingest(args) -> None:
    import structlog

    from documind.ingest import UnsupportedFileError
    from documind.pipeline import ingest_file

    log = structlog.get_logger()
    embedder, store = _components()
    for path in args.paths:
        try:
            ingest_file(path, embedder, store)
        except (UnsupportedFileError, FileNotFoundError) as e:
            log.warning("skipped", path=path, reason=str(e))
    print(f"Koleksiyonda toplam {store.count()} chunk var.")


def cmd_search(args) -> None:
    from documind.pipeline import search

    embedder, store = _components()
    for i, hit in enumerate(search(args.query, embedder, store, args.k, args.mode), start=1):
        c = hit.chunk
        print(f"\n[{i}] skor={hit.score:.3f}  {c.source} s.{c.page}")
        print("    " + c.text[:300].replace("\n", " ") + ("…" if len(c.text) > 300 else ""))


def cmd_eval(args) -> None:
    from documind.evaluation import evaluate_retrieval, load_questions, load_runs, save_run

    if args.compare:
        runs = load_runs()
        if not runs:
            sys.exit("Kayıtlı deney yok. Önce: documind eval --label baseline")
        keys = list(runs[-1].summary)
        print(f"{'deney':<28}" + "".join(f"{k:>9}" for k in keys))
        for r in runs:
            print(f"{r.label[:27]:<28}" + "".join(f"{r.summary.get(k, 0):>9.3f}" for k in keys))
        return

    embedder, store = _components()
    report = evaluate_retrieval(load_questions(args.questions), embedder, store, args.k, args.mode)
    for r in report.results:
        mark = f"#{r.rank}" if r.rank else "YOK"
        print(f"{mark:>4}  s.{r.question.page}  {r.question.question}")
    print(f"\n{len(report.results)} soru, {report.seconds}s → {report.summary()}")
    if args.label:
        print(f"Kaydedildi: {save_run(report, args.label, search_mode=args.mode)}")


def cmd_reset(args) -> None:
    from documind.retrieval import VectorStore

    store = VectorStore()
    n = store.count()
    store.reset()
    print(
        f"'{store.collection}' koleksiyonu silindi ({n} chunk). Yeniden yükle: documind ingest ..."
    )


def cmd_ui(args) -> None:
    import subprocess
    from pathlib import Path

    app = Path(__file__).parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app)], check=False)


def main() -> None:
    from documind.logging import setup_logging

    setup_logging()
    p = argparse.ArgumentParser(prog="documind")
    sub = p.add_subparsers(dest="cmd", required=True)

    ping = sub.add_parser("ping", help="LLM bağlantısını test et")
    ping.add_argument("prompt", nargs="?", default="Tek kelimeyle cevap ver: hazır mısın?")
    ping.set_defaults(func=cmd_ping)

    ing = sub.add_parser("ingest", help="Belgeleri parçala, embed et, Qdrant'a yükle")
    ing.add_argument("paths", nargs="+")
    ing.set_defaults(func=cmd_ingest)

    srch = sub.add_parser("search", help="Anlamsal arama")
    srch.add_argument("query")
    srch.add_argument("-k", type=int, default=None)
    srch.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=None)
    srch.set_defaults(func=cmd_search)

    ev = sub.add_parser("eval", help="Retrieval değerlendirmesi")
    ev.add_argument("-k", type=int, default=5)
    ev.add_argument("--questions", default="evals/questions.jsonl")
    ev.add_argument("--label", help="sonucu bu isimle evals/runs/ altına kaydet")
    ev.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=None)
    ev.add_argument("--compare", action="store_true", help="kayıtlı deneyleri karşılaştır")
    ev.set_defaults(func=cmd_eval)

    sub.add_parser("ui", help="Streamlit arayüzünü aç").set_defaults(func=cmd_ui)
    sub.add_parser("reset", help="Qdrant koleksiyonunu sil").set_defaults(func=cmd_reset)

    args = p.parse_args()
    try:
        args.func(args)
    except Exception as e:
        # Servis kapalıysa 100 satırlık traceback yerine ne yapılacağını söyle
        msg = str(e)
        if (isinstance(e, ValueError) and "satır" in msg) or type(e).__name__ == "SchemaError":
            sys.exit(msg)
        if "6333" in msg or "qdrant" in type(e).__module__:
            sys.exit(f"Qdrant'a ulaşılamıyor ({msg}).\nÇalıştır: docker compose up -d")
        if "Connection" in type(e).__name__ or "Connection error" in msg:
            sys.exit(f"Ollama'ya ulaşılamıyor ({msg}).\nÇalıştır: ollama serve")
        raise
