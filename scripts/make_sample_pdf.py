"""Örnek belgeyi üretir: samples/nova_calisan_el_kitabi.pdf

Hayali bir şirketin çalışan el kitabı. Bilerek net, doğrulanabilir bilgiler içeriyor
(gün sayıları, tutarlar, süreler): 6. adımda bu bilgilerden değerlendirme soruları
yazıp sistemin doğru cevabı doğru sayfadan bulup bulmadığını ölçeceğiz.

Çalıştırma: uv run python scripts/make_sample_pdf.py
"""

from pathlib import Path

from fpdf import FPDF

FONT_CANDIDATES = [  # Türkçe karakterler için Unicode TTF gerekli
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]

TITLE = "Nova Teknoloji A.Ş. — Çalışan El Kitabı (Sürüm 3.2, Ocak 2026)"

PAGES = [
    (
        "1. Giriş ve Çalışma Saatleri",
        [
            "Bu el kitabı, Nova Teknoloji A.Ş. bünyesinde tam zamanlı ve yarı zamanlı çalışan "
            "tüm personel için geçerlidir. Stajyerler için ayrıca Staj Yönergesi uygulanır. "
            "El kitabında yer almayan konularda İnsan Kaynakları (İK) birimine "
            "ik@novatek.example adresinden ulaşılabilir.",
            "Standart çalışma haftası 40 saattir. Çekirdek çalışma saatleri hafta içi 10:00 ile "
            "16:00 arasıdır; bu saatlerde tüm çalışanların ulaşılabilir olması beklenir. "
            "Çekirdek saatler dışında çalışanlar, yöneticilerinin onayıyla günlük başlangıç "
            "saatlerini 07:30 ile 10:00 arasında esnek olarak belirleyebilir.",
            "Fazla mesai yalnızca yöneticinin önceden yazılı onayıyla yapılabilir. Onaylı fazla "
            "mesai saatleri, normal saat ücretinin yüzde 50 fazlasıyla ödenir. Çalışan dilerse "
            "ödeme yerine fazla mesainin 1,5 katı kadar serbest zaman kullanabilir.",
        ],
    ),
    (
        "2. İzinler",
        [
            "Yıllık ücretli izin: Kıdemi 1 ile 5 yıl arasında olan çalışanlar yılda 20 iş günü, "
            "5 yıldan fazla kıdemi olan çalışanlar yılda 26 iş günü yıllık izin hakkına sahiptir. "
            "Kullanılmayan yıllık iznin en fazla 5 günü bir sonraki yıla devredilebilir; "
            "devreden izin 31 Mart'a kadar kullanılmazsa yanar.",
            "İzin talepleri, izin başlangıcından en az 10 iş günü önce İK portalı üzerinden "
            "yapılmalıdır. 3 iş gününden kısa izinler için bu süre 2 iş günüdür.",
            "Hastalık izni: Yılda 10 iş gününe kadar ücretli hastalık izni kullanılabilir. "
            "Art arda 2 günü aşan hastalık izinlerinde doktor raporu zorunludur.",
            "Diğer izinler: Evlilik izni 5 iş günü, babalık izni 10 iş günü, birinci derece "
            "yakının vefatında 5 iş günü ücretli izin verilir. Doğum izni yasal süreler "
            "çerçevesinde uygulanır; ek olarak 4 hafta ücretli şirket izni tanınır.",
        ],
    ),
    (
        "3. Masraflar ve Seyahat",
        [
            "İş amaçlı tüm masraflar, harcama tarihinden itibaren en geç 30 gün içinde masraf "
            "sistemine fişleriyle birlikte girilmelidir. 30 günü geçen masraflar geri ödenmez. "
            "Onaylanan masraflar, onayı izleyen ayın 15'inde maaşla birlikte ödenir.",
            "Onay yetkileri: 2.000 TL'ye kadar olan masrafları doğrudan yönetici onaylar. "
            "2.000 TL ile 10.000 TL arasındaki masraflar ek olarak bölüm direktörü onayı "
            "gerektirir. "
            "10.000 TL üzerindeki masraflar için harcamadan önce Finans biriminin yazılı onayı "
            "alınmalıdır.",
            "Yurt içi seyahatte günlük yemek harcırahı 750 TL'dir. Konaklamada gecelik üst "
            "limit İstanbul, Ankara ve İzmir için 4.500 TL, diğer şehirler için 3.000 TL'dir. "
            "Uçuşlarda ekonomi sınıfı kullanılır; 6 saati aşan uçuşlarda bölüm direktörü "
            "onayıyla business sınıfı tercih edilebilir.",
            "Kişisel araçla yapılan iş seyahatlerinde kilometre başına 9 TL ödenir.",
        ],
    ),
    (
        "4. Uzaktan Çalışma ve Ekipman",
        [
            "Nova Teknoloji hibrit çalışma modelini uygular: çalışanlar haftada en az 2 gün "
            "ofiste bulunur. Ofis günleri ekip bazında belirlenir; salı günleri tüm şirket "
            "için ortak ofis günüdür.",
            "Tam uzaktan çalışma, en az 6 aylık kıdemi olan çalışanlar için yönetici ve İK "
            "onayıyla mümkündür ve her yıl yeniden değerlendirilir. Yurt dışından uzaktan "
            "çalışma yılda en fazla 30 takvim günüyle sınırlıdır.",
            "Uzaktan çalışma desteği olarak her ay 1.200 TL internet ve elektrik yardımı "
            "maaşa eklenir. İşe başlayan her çalışana bir dizüstü bilgisayar ve bir harici "
            "monitör verilir. Ev ofis ekipmanı (sandalye, masa vb.) için çalışma süresi "
            "boyunca bir defaya mahsus 15.000 TL'ye kadar destek sağlanır.",
            "Şirket bilgisayarları 3 yılda bir yenilenir. Kayıp veya çalıntı cihazlar 24 saat "
            "içinde bt-destek@novatek.example adresine bildirilmelidir.",
        ],
    ),
    (
        "5. Bilgi Güvenliği ve Performans Değerlendirme",
        [
            "Tüm şirket hesaplarında iki adımlı doğrulama (2FA) zorunludur. Parolalar en az "
            "14 karakter olmalı ve şirketin onayladığı parola yöneticisinde saklanmalıdır. "
            "Müşteri verileri yalnızca şirket cihazlarında işlenebilir; kişisel e-posta "
            "veya bulut hesaplarına aktarılamaz.",
            "Bir güvenlik olayı (şüpheli e-posta, veri sızıntısı şüphesi vb.) fark edildiğinde "
            "en geç 1 saat içinde guvenlik@novatek.example adresine bildirilmelidir.",
            "Performans değerlendirmeleri yılda iki kez, haziran ve aralık aylarında yapılır. "
            "Değerlendirme; hedef gerçekleşmesi (yüzde 60), yetkinlikler (yüzde 30) ve "
            "360 derece geri bildirim (yüzde 10) bileşenlerinden oluşur.",
            "Yıllık prim, aralık değerlendirmesinin sonucuna göre belirlenir ve şubat ayında "
            "ödenir. Prim oranı, 'beklentinin üzerinde' değerlendirmesinde brüt maaşın 2 katına "
            "kadar çıkabilir.",
        ],
    ),
]


def find_font() -> str:
    for f in FONT_CANDIDATES:
        if Path(f).exists():
            return f
    raise SystemExit("Unicode TTF font bulunamadı; FONT_CANDIDATES listesine bir yol ekle.")


class HandbookPDF(FPDF):
    """Üst ve alt bilgi her sayfaya otomatik basılır (gerçek kurumsal belgelerdeki gibi)."""

    def header(self) -> None:
        self.set_font("U", size=9)
        self.cell(0, 6, TITLE, new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-15)
        self.set_font("U", size=9)
        self.cell(0, 8, f"Sayfa {self.page_no()}", align="C")


def main() -> None:
    pdf = HandbookPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_font("U", "", find_font())
    pdf.set_title(TITLE)

    for heading, paragraphs in PAGES:
        pdf.add_page()
        pdf.set_font("U", size=15)
        pdf.cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("U", size=11)
        for para in paragraphs:
            pdf.multi_cell(0, 6.5, para)
            pdf.ln(3)

    out = Path(__file__).resolve().parents[1] / "samples" / "nova_calisan_el_kitabi.pdf"
    out.parent.mkdir(exist_ok=True)
    pdf.output(str(out))
    print(f"yazıldı: {out}")


if __name__ == "__main__":
    main()
