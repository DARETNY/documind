"""Dosyaları okuyup Document'e çevirir. Desteklenen: .pdf, .md, .txt

Belge id'si = dosya içeriğinin SHA-256'sı (ilk 16 hane).
Neden? Aynı dosyayı tekrar yüklemek kopya üretmesin (idempotency),
ama dosya değişirse yeni id alsın.
"""

import hashlib
import re
from collections import Counter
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


def _norm(line: str) -> str:
    return " ".join(line.split()).lower()


def _signature(line: str) -> str:
    """Rakamları '#' yap: "Sayfa 3" → "sayfa #". Sayfa numaralı satırları gruplamak için."""
    return re.sub(r"\d+", "#", _norm(line))


def strip_headers_footers(texts: list[str], edge: int = 2, min_ratio: float = 0.6) -> list[str]:
    """Sayfaların çoğunda baştaki/sondaki satırlarda tekrar eden üst/alt bilgiyi sil.

    Neden? "Şirket A.Ş. — El Kitabı" ve "Sayfa 3" gibi satırlar her chunk'a girer, tüm
    vektörleri birbirine benzetir ve skorların ayrışmasını azaltır (gürültü).

    Kurallar (belgeye özel kelime aramadan, genel):
    1. Çoğu sayfanın kenarında BİREBİR aynı olan satır → üst/alt bilgi (ör. belge başlığı).
    2. Sadece rakamı değişen satır ("Sayfa 1", "Sayfa 2") → yalnızca içindeki sayı o sayfanın
       numarasıysa silinir. Böylece "Bölüm 4", "Madde 12" gibi içerik satırları korunur.
    3. Bir sayfa tamamen boşalacaksa o sayfaya dokunulmaz.

    Bilinen sınır: her sayfanın kenarında numarası tam o sayfanın numarası olan bir içerik
    satırı varsa ("Bölüm 3" 3. sayfada, "Bölüm 4" 4. sayfada...) o da silinir.
    """
    if len(texts) < 3:  # 1-2 sayfada "tekrar" istatistiği güvenilmez
        return texts
    pages = [t.splitlines() for t in texts]

    def edges(lines: list[str]) -> list[str]:
        return [ln for ln in lines[:edge] + lines[-edge:] if ln.strip()]

    exact = Counter(n for lines in pages for n in {_norm(ln) for ln in edges(lines)})
    sig = Counter(s for lines in pages for s in {_signature(ln) for ln in edges(lines)})
    threshold = min_ratio * len(pages)
    repeated_exact = {n for n, c in exact.items() if c >= threshold}
    repeated_sig = {s for s, c in sig.items() if c >= threshold and "#" in s}

    out = []
    for page_no, lines in enumerate(pages, start=1):

        def is_noise(i: int, ln: str, page_no: int = page_no, lines: list[str] = lines) -> bool:
            if not (i < edge or i >= len(lines) - edge):
                return False
            if _norm(ln) in repeated_exact:
                return True
            numbers = re.findall(r"\d+", ln)
            return _signature(ln) in repeated_sig and str(page_no) in numbers

        keep = [ln for i, ln in enumerate(lines) if not is_noise(i, ln)]
        out.append("\n".join(keep) if any(k.strip() for k in keep) else "\n".join(lines))
    return out


def load(path: str | Path, strip_headers: bool = True) -> Document:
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

    if strip_headers:
        texts = strip_headers_footers(texts)

    pages = [
        Page(number=i, text=t)
        for i, t in enumerate((_clean(t) for t in texts), start=1)
        if t  # boş sayfaları (ör. taranmış görüntü) atla
    ]
    return Document(id=doc_id, source=path.name, pages=pages)
