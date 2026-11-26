"""Metni, embedding modeline uygun büyüklükte parçalara (chunk) böler.

Strateji: "recursive" bölme (LangChain'in RecursiveCharacterTextSplitter'ının mantığı).
Metni önce paragraflardan, sığmazsa cümlelerden, o da olmazsa kelimelerden böleriz.
Böylece parçalar mümkün olduğunca doğal sınırlarda biter, anlam bölünmez.

Ardından küçük parçaları `size` dolana kadar birleştiririz. Her yeni chunk,
öncekinin sonundan `overlap` kadar metinle başlar: sınıra denk gelen
bir bilgi iki chunk'ta da bulunsun diye.

Chunk'lar sayfa sınırını aşmaz: böylece her chunk'ın tek ve kesin bir sayfa numarası olur.
"""

import re

from documind.ingest.models import Chunk, Document

# Büyükten küçüğe bölme noktaları: paragraf > satır > cümle sonu > kelime
SEPARATORS = [r"\n\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Metni, her parçası en fazla `size` karakter olacak şekilde doğal sınırlardan böl."""
    if len(text) <= size:
        return [text]
    if not seps:  # hiçbir ayırıcı işe yaramadı (çok uzun tek kelime): sert kes
        return [text[i : i + size] for i in range(0, len(text), size)]

    parts = [p for p in re.split(seps[0], text) if p.strip()]
    out: list[str] = []
    for p in parts:
        out.extend(_split(p, size, seps[1:]) if len(p) > size else [p])
    return out


def _merge(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Küçük parçaları `size`'a kadar birleştir; her chunk'a öncekinin kuyruğunu ekle."""
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            # kuyruğu kelime başından başlat
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = f"{tail} {piece}".strip()
            if len(current) > size:  # kuyruk + parça sığmıyorsa kuyruğu bırak
                current = piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("0 <= overlap < size olmalı")
    return _merge(_split(text, size, SEPARATORS), size, overlap)


def chunk_document(doc: Document, size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        for text in chunk_text(page.text, size, overlap):
            i = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.id}:{page.number}:{i}",
                    doc_id=doc.id,
                    source=doc.source,
                    page=page.number,
                    index=i,
                    text=text,
                )
            )
    return chunks
