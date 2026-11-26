"""Komut satırı. Şimdilik tek komut: modele bağlantıyı test eden `ping`.
Sonraki adımlarda `ingest`, `ask`, `eval` buraya eklenecek.
"""

import argparse
import sys


def main() -> None:
    from documind.llm import LLMClient
    from documind.logging import setup_logging

    setup_logging()
    p = argparse.ArgumentParser(prog="documind")
    sub = p.add_subparsers(dest="cmd", required=True)
    ping = sub.add_parser("ping", help="LLM bağlantısını test et")
    ping.add_argument("prompt", nargs="?", default="Tek kelimeyle cevap ver: hazır mısın?")
    args = p.parse_args()

    if args.cmd == "ping":
        try:
            print(LLMClient().complete(args.prompt).text)
        except Exception as e:  # kullanıcıya anlaşılır hata, stack trace değil
            sys.exit(f"LLM'e ulaşılamadı: {e}\nOllama çalışıyor mu? `ollama serve`")
