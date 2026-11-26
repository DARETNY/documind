import pytest
from fpdf import FPDF

from documind.ingest import UnsupportedFileError, chunk_document, chunk_text, load


@pytest.fixture
def pdf(tmp_path):
    """Testte gerçek bir PDF üret: 2 dolu sayfa + 1 boş sayfa."""
    p = FPDF()
    p.set_font("Helvetica", size=11)
    for text in ["Izin politikasi: yilda 20 is gunu.", None, "Masraflar 30 gun icinde onaylanir."]:
        p.add_page()
        if text:
            p.multi_cell(0, 8, text)
    path = tmp_path / "politika.pdf"
    p.output(str(path))
    return path


# --- loader ---


def test_pdf_pages_keep_numbers_and_skip_empty(pdf):
    doc = load(pdf)
    assert doc.source == "politika.pdf"
    assert [pg.number for pg in doc.pages] == [1, 3]  # boş 2. sayfa atlandı, numaralar korundu
    assert "20 is gunu" in doc.pages[0].text


def test_same_content_same_id(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("aynı içerik")
    b.write_text("aynı içerik")
    assert load(a).id == load(b).id


def test_unsupported_file(tmp_path):
    f = tmp_path / "x.docx"
    f.write_bytes(b"...")
    with pytest.raises(UnsupportedFileError):
        load(f)


# --- chunker ---

TEXT = "\n\n".join(
    f"Paragraf {i}. " + " ".join(f"kelime{i}_{j}." for j in range(30)) for i in range(10)
)


def test_chunks_respect_size():
    chunks = chunk_text(TEXT, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_no_content_lost():
    chunks = chunk_text(TEXT, size=300, overlap=50)
    joined = " ".join(chunks)
    for word in TEXT.split():
        assert word in joined


def test_consecutive_chunks_overlap():
    chunks = chunk_text(TEXT, size=300, overlap=80)
    shared = set(chunks[0].split()[-3:]) & set(chunks[1].split())
    assert shared, "ardışık chunk'lar ortak metin paylaşmalı"


def test_short_text_is_single_chunk():
    assert chunk_text("kısa metin", size=100, overlap=10) == ["kısa metin"]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("x", size=100, overlap=100)


def test_chunk_document_metadata(pdf):
    chunks = chunk_document(load(pdf), size=200, overlap=20)
    assert [c.page for c in chunks] == [1, 3]
    assert chunks[0].id.endswith(":1:0") and chunks[1].index == 1
    # tekrar çalıştırınca id'ler aynı (deterministik)
    assert [c.id for c in chunks] == [c.id for c in chunk_document(load(pdf), 200, 20)]
