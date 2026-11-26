"""Dosyaları okuyup Document'e çevirir. Desteklenen: .pdf, .md, .txt

Belge id'si = dosya içeriğinin SHA-256'sı (ilk 16 hane).
Neden? Aynı dosyayı tekrar yüklemek kopya üretmesin (idempotency),
ama dosya değişirse yeni id alsın.
"""

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from documind.ingest.models import Document, Page

SUPPORTED = {".pdf", ".md", ".txt"}


class UnsupportedFileError(ValueError):
    pass


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(\w)", r"\1", text)  # satır sonunda tireyle bölünmüş kelimeleri birleştir
    text = re.sub(r"[ \t]+", " ", text)  # fazla boşluklar
    text = re.sub(r"\n{3,}", "\n\n", text)  # paragraf yapısını koru, fazlasını at
    return text.strip()


def load(path: str | Path) -> Document:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedFileError(f"{path.name}: desteklenmeyen tür ({', '.join(SUPPORTED)})")

    raw = path.read_bytes()
    doc_id = hashlib.sha256(raw).hexdigest()[:16]

    if suffix == ".pdf":
        reader = PdfReader(path)
        texts = [p.extract_text() or "" for p in reader.pages]
    else:
        texts = [raw.decode("utf-8", errors="replace")]  # düz metin: tek "sayfa"

    pages = [
        Page(number=i, text=t)
        for i, t in enumerate((_clean(t) for t in texts), start=1)
        if t  # boş sayfaları (ör. taranmış görüntü) atla
    ]
    return Document(id=doc_id, source=path.name, pages=pages)
