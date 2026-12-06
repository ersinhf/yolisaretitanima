"""GTSRB'deki 43 sınıfın Türkçe adları (indeks = sınıf numarası)."""

CLASS_NAMES = [
    "Hız sınırı 20",                       # 0
    "Hız sınırı 30",                       # 1
    "Hız sınırı 50",                       # 2
    "Hız sınırı 60",                       # 3
    "Hız sınırı 70",                       # 4
    "Hız sınırı 80",                       # 5
    "Hız sınırı 80 sonu",                  # 6
    "Hız sınırı 100",                      # 7
    "Hız sınırı 120",                      # 8
    "Öndeki taşıtı geçmek yasak",          # 9
    "Kamyonlar için geçmek yasak",         # 10
    "Kavşakta ana yol",                    # 11
    "Ana yol",                             # 12
    "Yol ver",                             # 13
    "Dur",                                 # 14
    "Taşıt giremez",                       # 15
    "Kamyon giremez",                      # 16
    "Girişi olmayan yol",                  # 17
    "Dikkat",                              # 18
    "Sola tehlikeli viraj",                # 19
    "Sağa tehlikeli viraj",                # 20
    "Tehlikeli devamlı virajlar",          # 21
    "Kasisli yol",                         # 22
    "Kaygan yol",                          # 23
    "Sağdan daralan yol",                  # 24
    "Yol çalışması",                       # 25
    "Işıklı işaret cihazı",                # 26
    "Yaya geçidi",                         # 27
    "Okul geçidi",                         # 28
    "Bisiklet geçebilir",                  # 29
    "Gizli buzlanma",                      # 30
    "Vahşi hayvanlar geçebilir",           # 31
    "Bütün yasaklama sonu",                # 32
    "İleriden sağa mecburi yön",           # 33
    "İleriden sola mecburi yön",           # 34
    "İleri mecburi yön",                   # 35
    "İleri ve sağa mecburi yön",           # 36
    "İleri ve sola mecburi yön",           # 37
    "Sağdan gidiniz",                      # 38
    "Soldan gidiniz",                      # 39
    "Ada etrafında dönünüz",               # 40
    "Geçme yasağı sonu",                   # 41
    "Kamyonlar için geçme yasağı sonu",    # 42
    # --- Reddetme sınıfları (yalnızca "_ret" modelleri; GTSRB'de yok) ---
    "Levha değil",                         # 43: lamba, araç arkası vb. yanlış tespitler
    "Tanınmayan levha",                    # 44: 43 sınıfın dışında kalan gerçek levhalar
]

# --- Türkiye'ye özgü ek sınıflar (yalnızca "_tr" modelleri) ---
# (ad, Wikimedia çizim kodu veya None, kategori)
TURKISH_EXTRA = [
    ("Park etmek yasaktır", "P-1", "Yasaklama"),                       # 45
    ("Duraklamak ve park etmek yasaktır", "P-2", "Yasaklama"),         # 46
    ("Sağa dönülmez", "TT-26a", "Yasaklama"),                          # 47
    ("Sola dönülmez", "TT-26b", "Yasaklama"),                          # 48
    ("U dönüşü yasaktır", "TT-26c", "Yasaklama"),                      # 49
    ("Yayalar giremez", "TT-12", "Yasaklama"),                         # 50
    ("Azami yükseklik", "TT-21", "Yasaklama"),                         # 51
    ("Hız sınırı 40", "TT-29-40", "Hız sınırı"),                       # 52
    ("Hız sınırı 90", "TT-29-90", "Hız sınırı"),                       # 53
    ("Sağdan katılan yol", "T-23a", "Tehlike uyarısı"),                # 54
    ("Soldan katılan yol", "T-23b", "Tehlike uyarısı"),                # 55
    ("Sağdan tali yol kavşağı", "T-22b", "Tehlike uyarısı"),           # 56
    ("Soldan tali yol kavşağı", "T-22c", "Tehlike uyarısı"),           # 57
    ("Durak", "B-22", "Bilgi"),                                        # 58
    ("Park yeri", None, "Bilgi"),                                      # 59
    ("Yaya geçidi (bilgi levhası)", "B-14a", "Bilgi"),                 # 60: mavi kare, tek yaya
    ("Okul geçidi (bilgi levhası)", "B-14b", "Bilgi"),                 # 61: mavi kare, iki çocuk
    # --- Tüm Türk levha seti (62+). Adlar Karayolları levha listesine göre, çizimlere bakılarak verildi;
    # birden fazla çizim kodu aynı anlamdaki varyantları tek sınıfta toplar. ---
    # Tehlike uyarı levhaları
    ("Sağa tehlikeli devamlı virajlar", "T-2a", "Tehlike uyarısı"),
    ("Tehlikeli eğim (iniş)", "T-3a", "Tehlike uyarısı"),
    ("Tehlikeli eğim (çıkış)", "T-3b", "Tehlike uyarısı"),
    ("İki taraftan daralan yol", "T-4a", "Tehlike uyarısı"),
    ("Soldan daralan yol", "T-4c", "Tehlike uyarısı"),
    ("Açılan köprü", "T-5", "Tehlike uyarısı"),
    ("Rıhtım veya kıyı", "T-6", "Tehlike uyarısı"),
    ("Gevşek malzemeli yol", "T-9", "Tehlike uyarısı"),
    ("Kaya düşebilir", "T-10", "Tehlike uyarısı"),
    ("Evcil hayvanlar geçebilir", "T-14a", "Tehlike uyarısı"),
    ("Alçak uçuş", "T-17", "Tehlike uyarısı"),
    ("Yandan rüzgâr", "T-18", "Tehlike uyarısı"),
    ("İki yönlü trafik", "T-19", "Tehlike uyarısı"),
    ("Kontrolsüz kavşak", "T-21", "Tehlike uyarısı"),
    ("Kademeli kavşak", ["T-22d", "T-22e"], "Tehlike uyarısı"),
    ("Dönel kavşak", "T-24", "Tehlike uyarısı"),
    ("Kontrollü demiryolu geçidi", "T-25", "Tehlike uyarısı"),
    ("Kontrolsüz demiryolu geçidi", "T-26", "Tehlike uyarısı"),
    ("Demiryolu geçidi (tek hat)", "T-27a", "Tehlike uyarısı"),
    ("Demiryolu geçidi (çok hat)", "T-27b", "Tehlike uyarısı"),
    ("Bozuk satıhlı yol", "T-36", "Tehlike uyarısı"),
    ("Trafik sıkışıklığı", "T-38", "Tehlike uyarısı"),
    ("Tramvay", "T-39", "Tehlike uyarısı"),
    # Yasaklama ve kısıtlama levhaları
    ("Karşıdan gelene yol ver", "TT-3", "Yasaklama"),
    ("Otomobil giremez", "TT-6", "Yasaklama"),
    ("Motosiklet giremez", "TT-7", "Yasaklama"),
    ("Bisiklet giremez", "TT-8", "Yasaklama"),
    ("Motorlu bisiklet giremez", "TT-9", "Yasaklama"),
    ("Otobüs giremez", "TT-10b", "Yasaklama"),
    ("Römorklu taşıt giremez", "TT-11", "Yasaklama"),
    ("Hayvan arabası giremez", "TT-13", "Yasaklama"),
    ("El arabası giremez", "TT-14", "Yasaklama"),
    ("Traktör giremez", "TT-15", "Yasaklama"),
    ("Tehlikeli madde taşıyan taşıt giremez", ["TT-16a", "TT-16b", "TT-17"], "Yasaklama"),
    ("Motorlu taşıtlar giremez", ["TT-18", "TT-19"], "Yasaklama"),
    ("Azami genişlik", "TT-20", "Yasaklama"),
    ("Azami uzunluk", "TT-22", "Yasaklama"),
    ("Azami dingil ağırlığı", "TT-23", "Yasaklama"),
    ("Azami ağırlık", "TT-24", "Yasaklama"),
    ("Taşıtlar arası asgari mesafe", "TT-25", "Yasaklama"),
    ("Sesli işaret yasak", "TT-30", "Yasaklama"),
    ("Gümrük", "TT-31", "Yasaklama"),
    ("Hız sınırı 130", "TT-29-130", "Hız sınırı"),
    ("Hız sınırı 140", "TT-29-140", "Hız sınırı"),
    ("Okul bölgesi hız sınırı", "TT-29b", "Hız sınırı"),
    ("Hız sınırı sonu (30-90)", ["TT-33-30", "TT-33-40", "TT-33-50", "TT-33-60", "TT-33-70", "TT-33-90"], "Yasak sonu"),
    ("Hız bölgesi sonu", "TT-33b", "Yasak sonu"),
    # Mecburiyet levhaları
    ("Sağa mecburi yön", "TT-35a", "Mecburi yön"),
    ("Sola mecburi yön", "TT-35b", "Mecburi yön"),
    ("Sağa ve sola mecburi yön", "TT-35f", "Mecburi yön"),
    ("Sağdan veya soldan gidiniz", "TT-36c", "Mecburi yön"),
    ("Mecburi bisiklet yolu", "TT-38a", "Mecburi yön"),
    ("Mecburi bisiklet yolu sonu", "TT-38b", "Mecburi yön"),
    ("Mecburi yaya yolu", "TT-39a", "Mecburi yön"),
    ("Mecburi yaya yolu sonu", "TT-39b", "Mecburi yön"),
    ("Mecburi atlı yolu", "TT-40a", "Mecburi yön"),
    ("Mecburi atlı yolu sonu", "TT-40b", "Mecburi yön"),
    ("Asgari hız sınırı", "TT-41a-30", "Mecburi yön"),
    ("Asgari hız sınırı sonu", "TT-41b-30", "Mecburi yön"),
    ("Zincir takmak mecburi", "TT-42a", "Mecburi yön"),
    ("Zincir takma mecburiyeti sonu", "TT-42b", "Mecburi yön"),
    ("Tehlikeli madde taşıyanlar için yön", ["TT-43a", "TT-43b", "TT-43c"], "Mecburi yön"),
    ("Yaya ve bisiklet yolu", ["TT-44a", "TT-45a"], "Mecburi yön"),
    ("Yaya ve bisiklet yolu sonu", ["TT-44b", "TT-45b"], "Mecburi yön"),
    # Bilgi levhaları
    ("Yaya bölgesi", ["B-14c", "B-14d", "B-14e", "B-14f"], "Bilgi"),
    ("Hastane", "B-15", "Bilgi"),
    ("Çıkmaz yol", "B-17", "Bilgi"),
    ("Otoyol başlangıcı", "B-18", "Bilgi"),
    ("Otoyol sonu", "B-19", "Bilgi"),
    ("Motorlu taşıt yolu", "B-20", "Bilgi"),
    ("Motorlu taşıt yolu sonu", "B-21", "Bilgi"),
    ("İlk yardım", "B-23", "Bilgi"),
    ("Tamirhane", "B-24", "Bilgi"),
    ("Telefon", "B-25", "Bilgi"),
    ("Akaryakıt istasyonu", "B-26", "Bilgi"),
    ("Otel / motel", "B-27", "Bilgi"),
    ("Lokanta", "B-28", "Bilgi"),
    ("Çay / kahve", "B-29", "Bilgi"),
    ("İçme suyu", "B-30", "Bilgi"),
    ("Piknik yeri", "B-31", "Bilgi"),
    ("Kamp ve karavan yeri", ["B-33", "B-34", "B-35"], "Bilgi"),
    ("Pansiyon", "B-36", "Bilgi"),
    ("Karşı yönden gelene göre öncelik", "B-37", "Bilgi"),
    ("Ana yol sonu", "B-39", "Öncelik"),
    ("Jandarma", "B-40", "Bilgi"),
    ("Polis", "B-41", "Bilgi"),
    ("Yangın tehlikesi", "B-42", "Bilgi"),
    ("Turizm danışma", "B-44", "Bilgi"),
    ("Tünel", "B-49", "Bilgi"),
    ("U dönüş yeri", "B-53a", "Bilgi"),
    ("Yaya öncelikli yol", "B-56", "Bilgi"),
    ("Yaya öncelikli yol sonu", "B-57", "Bilgi"),
    ("Tren istasyonu", "B-58a", "Bilgi"),
    ("Otobüs terminali", "B-58b", "Bilgi"),
    ("Tramvay durağı", "B-59", "Bilgi"),
    ("Sanayi bölgesi", "B-60", "Bilgi"),
    ("Elektronik denetleme (kamera)", "B-61a", "Bilgi"),
    # ETÜ Trafik Levhaları Veri Kümesi ile eklenen yönlendirme/uyarı panoları (159-162)
    ("Hemzemin geçide yaklaşım", ["T-28a-b", "T-29a-b"], "Yönlendirme"),
    ("Viraj yön levhası", ["T-33a", "T-33b"], "Yönlendirme"),
    ("Refüj başı", "T-34a-b", "Yönlendirme"),
    ("Dönüş adası", "T-35", "Yönlendirme"),
    # Trafik ışıkları (163-165): Roboflow "Trafik işaretleri veriseti"nin ışık kutuları
    ("Kırmızı ışık", None, "Trafik ışığı"),
    ("Sarı ışık", None, "Trafik ışığı"),
    ("Yeşil ışık", None, "Trafik ışığı"),
]
TR_FIRST = 45
CLASS_NAMES += [n for n, _, _ in TURKISH_EXTRA]

# Raporda kullanmak için levhaları kategorilere ayırıyoruz
CATEGORIES = {
    "Hız sınırı": [0, 1, 2, 3, 4, 5, 7, 8],
    "Yasaklama": [9, 10, 15, 16, 17],
    "Yasak sonu": [6, 32, 41, 42],
    "Tehlike uyarısı": [11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
    "Mecburi yön": [33, 34, 35, 36, 37, 38, 39, 40],
    "Öncelik": [12, 13, 14],
    "Tanınmayan": [44],
    "Bilgi": [],
    "Yönlendirme": [],     # şerit/viraj panoları: kırmızı çerçeve kontrolü uygulanmaz
    "Trafik ışığı": [],
}
for _i, (_n, _code, _cat) in enumerate(TURKISH_EXTRA):
    CATEGORIES[_cat].append(TR_FIRST + _i)


def tr_codes(code):
    """TURKISH_EXTRA kod alanı: tek kod, kod listesi veya None -> liste"""
    return [] if code is None else [code] if isinstance(code, str) else list(code)

NUM_CLASSES = 43            # GTSRB sınıfları (tüm değerlendirmeler bunlar üzerinde)
REJECT_CLASS = 43           # "Levha değil": pipeline bu tespitleri atar
UNKNOWN_CLASS = 44          # "Tanınmayan levha"
NUM_CLASSES_EXT = 45        # reddetme sınıflı modeller ("_ret")
NUM_CLASSES_TR = len(CLASS_NAMES)   # + Türkiye ek sınıfları ("_tr")
