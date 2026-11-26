"""Komut satırı.

documind ping                      # LLM bağlantısını test et
documind ingest belge.pdf [...]    # belgeleri chunk'la, data/chunks.jsonl'e yaz
"""

import argparse
import sys
from pathlib import Path


def cmd_ping(args) -> None:
    from documind.llm import LLMClient

    try:
        print(LLMClient().complete(args.prompt).text)
    except Exception as e:  # kullanıcıya anlaşılır hata, stack trace değil
        sys.exit(f"LLM'e ulaşılamadı: {e}\nOllama çalışıyor mu? `ollama serve`")


def cmd_ingest(args) -> None:
    import structlog

    from documind.config import get_settings
    from documind.ingest import UnsupportedFileError, chunk_document, load

    log = structlog.get_logger()
    s = get_settings()
    out = Path(s.data_dir) / "chunks.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    # Var olan chunk'ları id'ye göre oku: aynı belge tekrar gelirse üzerine yazılır
    existing = {}
    if out.exists():
        from documind.ingest import Chunk

        for line in out.read_text().splitlines():
            c = Chunk.model_validate_json(line)
            existing[c.id] = c

    for path in args.paths:
        try:
            doc = load(path)
        except (UnsupportedFileError, FileNotFoundError) as e:
            log.warning("skipped", path=path, reason=str(e))
            continue
        chunks = chunk_document(doc, s.chunk_size, s.chunk_overlap)
        existing = {k: v for k, v in existing.items() if v.doc_id != doc.id}
        existing.update({c.id: c for c in chunks})
        log.info(
            "ingested", source=doc.source, doc_id=doc.id, pages=len(doc.pages), chunks=len(chunks)
        )

    out.write_text("".join(c.model_dump_json() + "\n" for c in existing.values()))
    print(f"{len(existing)} chunk → {out}")


def main() -> None:
    from documind.logging import setup_logging

    setup_logging()
    p = argparse.ArgumentParser(prog="documind")
    sub = p.add_subparsers(dest="cmd", required=True)

    ping = sub.add_parser("ping", help="LLM bağlantısını test et")
    ping.add_argument("prompt", nargs="?", default="Tek kelimeyle cevap ver: hazır mısın?")
    ping.set_defaults(func=cmd_ping)

    ing = sub.add_parser("ingest", help="Belgeleri parçala ve kaydet")
    ing.add_argument("paths", nargs="+")
    ing.set_defaults(func=cmd_ingest)

    args = p.parse_args()
    args.func(args)
