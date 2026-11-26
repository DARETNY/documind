"""Veri modelleri: sistemde dolaşan her şeyin şekli burada tanımlı.

Chunk, RAG'in temel birimi. Metnin yanında taşıdığı metadata (kaynak, sayfa)
sayesinde cevapta "rapor.pdf, s.7" diyebiliyoruz. Metadata'sız RAG, kaynak gösteremez.
"""

from pydantic import BaseModel, Field


class Page(BaseModel):
    number: int = Field(ge=1)  # insanlar için 1'den başlar
    text: str


class Document(BaseModel):
    id: str  # dosya içeriğinin hash'i: aynı dosya iki kez yüklenirse aynı id
    source: str  # dosya adı
    pages: list[Page]


class Chunk(BaseModel):
    id: str  # "<doc_id>:<sayfa>:<sıra>": deterministik, tekrar çalıştırınca değişmez
    doc_id: str
    source: str
    page: int
    index: int  # belge içindeki sırası
    text: str
