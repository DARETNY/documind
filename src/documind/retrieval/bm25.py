"""BM25: klasik kelime tabanlı arama, Qdrant'ın sparse (seyrek) vektörleriyle.

Vektör araması anlamı yakalar ama kesin terimlerde ("2FA", "10.000 TL", "rapor") zayıf kalabilir.
BM25 tam tersi: anlamı bilmez, ama soru ile metinde ORTAK KELİME varsa güçlüdür.
Hibrit arama ikisini birleştirir.

BM25 skoru, sorudaki her kelime için şunların çarpımlarının toplamıdır:
- IDF (nadirlik): kelime az chunk'ta geçiyorsa değerlidir ("harcırah"), her yerde geçiyorsa
  değersizdir ("çalışan"). Bunu Qdrant hesaplar (koleksiyon ayarında modifier=IDF).
- TF (sıklık, doygunluklu): kelime chunk'ta ne kadar çok geçerse o kadar iyi, ama azalan
  getiriyle (k1). Uzun chunk'lar bu yüzden haksız avantaj kazanmasın diye uzunlukla
  normalize edilir (b). Bunu burada, belgeyi yüklerken hesaplıyoruz.

Sparse vektör: {kelime_id: ağırlık} sözlüğü. 50.000 kelimelik bir sözlükte bir chunk'ta
sadece ~80 kelime olduğundan, sadece sıfır olmayanları saklarız ("seyrek").
"""

import re
import zlib
from collections import Counter

from qdrant_client import models

K1 = 1.2  # TF doygunluğu: kelime 10 kez geçse de 1 kez geçenin ~2 katından fazla saymaz
B = 0.75  # uzunluk normalizasyonu: 0 = yok, 1 = tam
AVG_LEN = 100  # ortalama chunk uzunluğu (token). Sabit tutarız: yeni belge eklenince eski
# vektörleri yeniden hesaplamamak için. ~800 karakterlik chunk ≈ 100 kelime.

STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "da", "de", "ki", "mi", "mı", "mu", "mü",
    "için", "gibi", "kadar", "daha", "en", "çok", "ne", "nasıl", "hangi", "kaç", "her", "olan",
    "olarak", "ise", "ama", "ancak", "ya", "sonra", "önce", "göre", "üzere", "tüm",
    "ben", "sen", "biz", "siz", "benim", "bana", "miyim", "mıyım", "muyum", "müyüm", "var", "yok",
}  # fmt: skip

STEM_LEN = 5


def _lower_tr(text: str) -> str:
    # Python'un lower()'ı Türkçe değil: "I".lower() = "i" (doğrusu "ı"), "İ".lower() = "i̇"
    return text.replace("I", "ı").replace("İ", "i").lower()


def tokenize(text: str) -> list[str]:
    """Metni BM25 terimlerine çevir.

    Kök bulma (stemming): Türkçe eklemeli bir dil: "izin", "izni", "iznini", "izinler"...
    Tam bir morfolojik çözümleyici yerine kelimenin ilk 5 harfini alıyoruz. Kaba ama Türkçe
    bilgi erişiminde bilinen, şaşırtıcı derecede iyi çalışan bir yöntem.
    """
    text = re.sub(r"(?<=\d)[.,](?=\d)", "", _lower_tr(text))  # "10.000" → "10000"
    words = re.findall(r"\w+", text)
    return [w if w.isdigit() else w[:STEM_LEN] for w in words if w not in STOPWORDS]


def _term_id(term: str) -> int:
    # Sözlük tutmak yerine kelimeyi sabit bir hash ile sayıya çeviriyoruz ("hashing trick").
    # crc32 her çalıştırmada aynı sonucu verir (Python'un hash()'i vermez).
    return zlib.crc32(term.encode()) & 0x7FFFFFFF


def _sparse(weights: dict[str, float]) -> models.SparseVector:
    merged: dict[int, float] = {}
    for term, w in weights.items():  # çok nadir hash çakışmalarında ağırlıkları topla
        merged[_term_id(term)] = merged.get(_term_id(term), 0.0) + w
    return models.SparseVector(indices=list(merged), values=list(merged.values()))


def encode_document(text: str) -> models.SparseVector:
    tokens = tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / AVG_LEN)
    return _sparse({t: tf * (K1 + 1) / (tf + norm) for t, tf in Counter(tokens).items()})


def encode_query(text: str) -> models.SparseVector:
    # Soruda her terim 1 ağırlık; IDF'i Qdrant ekler
    return _sparse(dict.fromkeys(tokenize(text), 1.0))
