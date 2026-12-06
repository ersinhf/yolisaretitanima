# Yol İşareti Tanıma

Trafik levhalarını görüntüde bulan ve sınıflandıran iki aşamalı bir sistem.
Görüntü İşleme dersi projesi. Kullanılan yöntemler: CNN, YOLOv8, ResNet.

```
Kamera / video karesi
   │
   ├─ 1. Tespit:          YOLOv8s (tek sınıf "levha")       → kutular
   ├─ 2. Ön işleme:       kırpma, yeniden boyutlandırma, (isteğe bağlı) CLAHE
   └─ 3. Sınıflandırma:   ResNet18 (112 px, varsayılan) veya CNN (48 px) → 43 levha türü
```

Sonuçlar ve yorumlar için: [docs/RAPOR.md](docs/RAPOR.md)

## Özet sonuçlar

| | Sonuç |
|---|---|
| Sınıflandırma, GTSRB test (3 tekrar ort.) | ResNet18 **%99,46**, CNN+CLAHE %99,17, klasik HOG+SVM %90,32 |
| Levha tespiti, GTSDB test | YOLOv8s **mAP@0.5 = 0,986** |
| Uçtan uca, GTSDB test | İki aşamalı **mAP@0.5 = 0,98**, tek aşamalı 43 sınıflı YOLO 0,62 |
| Hız (orta sınıf bir NVIDIA GPU, 1360×800) | ~12 ms/kare, video demosu 55 FPS |
| Türk levhaları (sentetik, ince ayarsız) | ResNet18 %91; DUR %100, yasak sonu levhaları zayıf |
| Türk sahnelerinde tespit | Roboflow testi recall 0,10 → **0,96**, ETÜ testi recall 0,40 → **0,79** |
| Sınıflandırıcı | 166 sınıf: 43 GTSRB + Levha değil + Tanınmayan + 118 Türk levhası/panosu + 3 trafik ışığı rengi |
| Trafik ışığı | Roboflow testinde ışıkların %92'si bulunuyor, renk doğruluğu %98; kırmızı hiç sarı sanılmadı |

## Masaüstü uygulaması: YolIsaretiTanima.exe

En kolay kullanım: proje klasöründeki **`YolIsaretiTanima.exe`** dosyasına çift tıklayın.

1. **Paket kontrolü:** Exe, Python ortamını ve gerekli paketleri (PyTorch, Ultralytics, OpenCV…)
   kontrol eder. Eksik varsa onayınızı alarak kurar: NVIDIA ekran kartı varsa CUDA'lı, yoksa CPU
   sürümü. İlk kurulum 1-4 GB indirir. Sonraki açılışlar birkaç saniye sürer.
2. **Uygulama açılır:**
   - **Fotoğraf aç / Klasör tara:** tek görüntü, birden fazla görüntü veya bir klasörün tamamı
   - **Video aç:** video oynatıcı. Boşluk tuşuyla duraklat/devam, ← → ile 5 sn atlanır, zaman
     çubuğuyla istenen yere gidilir. Video bitince kayıt yapılmaz, duraklar. Kaydetmek için
     **Bitir ve kaydet** düğmesine basın. 60 fps videolarda "Her 2. kare" seçeneği iki kat hızlıdır.
   - **Kamera:** canlı tanıma, kayıt alınır
   - **Levha görüntüleri:** Her levhanın en net karesi galeride gösterilir. Tıklayınca video o ana
     gider. **Sağ tık → Yanlış tespit** ile levha sayımdan çıkarılır ve kesitleri yeniden eğitim için
     `data/yanlis_tespitler/` klasörüne kaydedilir.
   - **Tanınmayan levhaları da göster:** Varsayılan olarak kapalı. Kapalıyken yalnızca adı bilinen
     levhalar gösterilir, sayılır ve kaydedilir. Açılınca sistemin levha olduğunu düşündüğü ama
     adını bilmediği nesneler de "Tanınmayan levha" olarak görünür.
   - **Trafik ışıkları:** Kutunun rengi ve etiketi o karedeki ışık rengini gösterir (kırmızı/sarı/
     yeşil). Listede her ışık bir kez "Trafik ışığı" olarak sayılır.
   - **Adet:** Levhalar kareler boyunca takip edilir (ByteTrack). Her fiziksel levha bir kez sayılır.
     En az 3 karede görülmeyen tespitler sayılmaz.
   - **Geçmiş ve veriler:** tüm taramalar. Çift tıklayınca her levha ekran görüntüsüyle listelenir.
     **Excel'e aktar** üç CSV üretir: taramalar, levhalar (her satır bir levha) ve kare kare tespitler.
   - **Sistem kontrolü:** Python, paket sürümleri, GPU, model dosyaları

**Türk sahneleriyle tespit modeli (varsayılan, `models/yolo_1cls_tr.pt`):**

```powershell
python src/prepare_detector_tr.py
python src/train_detector.py --data data/det_tr/data.yaml --name yolo_1cls_tr --weights models/yolo_1cls.pt --epochs 20 --extra-test data/det_tr/data_rf.yaml data/det_tr/data_etu.yaml
```

**Türkiye'ye özgü levhalar ve trafik ışıkları (166 sınıf, varsayılan sınıflandırıcı):** Roboflow "Trafik işaretleri veriseti"
(YOLOv8 formatında, `data/roboflow_tr/` klasörüne açılmış), ETÜ Trafik Levhaları Veri Kümesi
(`data/etu_tr/`), Wikimedia çizimleri ve uygulamada etiketlenen kesitlerle eğitilir:

```powershell
python src/build_reject_data.py --tr
python src/build_turkish_data.py
python src/train_classifier.py --model resnet18 --tr
```

Uygulamada sağ tık → **Levhayı etiketle…** ile seçilen ad kaydedilir ve kesitler
`data/etiketli_kesitler/<sınıf>/` klasörüne yazılır. Üç komut yeniden çalıştırıldığında model
bu örnekleri de öğrenir.

**Geri bildirimlerle modeli iyileştirmek (en kolay yol):** Uygulamada levhalara sağ tıklayıp
**"Yanlış tespit"** veya **"Levhayı etiketle…"** ile geri bildirim verin. Sonra **Sistem kontrolü →
"Geri bildirimlerle modeli yeniden eğit…"** düğmesine basın. Model ~15-20 dakikada yeniden eğitilir.
Mevcut model `models/yedek/` klasörüne yedeklenir ve eğitim başarısız olursa geri yüklenir.

Aynı işlemin komut satırından yapılışı (45 sınıflı eski model için):

```powershell
python src/build_reject_data.py
python src/train_classifier.py --model resnet18 --reject
```

Veriler proje klasöründe saklanır:

```
kayitlar/veriler.db          tüm taramalar ve tespitler (SQLite)
kayitlar/ciktilar/           işaretlenmiş fotoğraflar ve videolar
kayitlar/kesitler/           her levhanın ekran görüntüsü
kayitlar/disa_aktarim/       CSV dosyaları (Türkçe Excel'de doğrudan açılır)
kayitlar/uygulama_gunlugu.txt  hata ayıklama günlüğü
```

**Gereksinimler:** Windows 10/11, Python 3.10+ (exe, Python yoksa indirme sayfasını açar). Ayrıca
exe, `src/`, `desktop/`, `models/` klasörleri ve `requirements.txt` aynı klasörde olmalı. Exe tek
başına başka bir yere kopyalanırsa çalışmaz.

**Exe'yi yeniden derlemek için:**

```powershell
pip install pyinstaller
python desktop/build_exe.py
```

> Windows SmartScreen veya antivirüs, imzasız exe dosyaları için uyarı gösterebilir.
> "Ek bilgi → Yine de çalıştır" ile açılır. Exe'nin kaynak kodu: `desktop/launcher.py`.

## Kurulum

Python 3.10 veya üstü ve NVIDIA ekran kartı önerilir (CPU'da da çalışır ama eğitim yavaş olur).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> **Windows notu:** Proje çok uzun bir klasör yolundaysa PyTorch `WinError 206 (Dosya adı çok uzun)`
> hatası verebilir. Bu durumda sanal ortamı kısa bir yolda oluşturun, örneğin
> `python -m venv C:\venvs\yol-isareti`.

## Adım adım çalıştırma

Tüm komutlar proje klasöründen çalıştırılır.

| Adım | Komut | Ne yapar | Süre (orta sınıf GPU'da) |
|---|---|---|---|
| 1 | `python src/download_data.py` | GTSRB'yi indirir (sınıflandırma, 43 sınıf) | ~5 dk |
| 2 | `python src/analyze_data.py` | Veri analizi grafikleri → `outputs/eda/` | ~1 dk |
| 3 | `python src/train_classifier.py --model cnn` | Sıfırdan CNN | ~3 dk |
| 4 | `python src/train_classifier.py --model cnn --clahe` | CNN + CLAHE | ~3 dk |
| 5 | `python src/train_classifier.py --model resnet18` | ResNet18 transfer learning | ~4 dk |
| 6 | `python src/train_classifier.py --model resnet18 --clahe` | ResNet18 + CLAHE | ~4 dk |
| 7 | `python src/classic_baseline.py` | Klasik yöntem: HOG + HSV + SVM | ~3 dk |
| 8 | `python src/prepare_gtsdb.py` | GTSDB'yi indirir, YOLO formatına çevirir | ~10 dk |
| 9 | `python src/train_detector.py --variant 1cls` | YOLOv8 levha tespiti | ~20 dk |
| 10 | `python src/train_detector.py --variant 43cls` | Karşılaştırma için tek aşamalı YOLO | ~20 dk |
| 11 | `python src/evaluate_pipeline.py` | Uçtan uca karşılaştırma → `outputs/pipeline/` | ~2 dk |
| 12 | `python src/make_report_figures.py` | Rapor tabloları ve grafikleri → `outputs/rapor/` | <1 dk |

**Tekrar deneyleri (isteğe bağlı):** 3-6. adımları `--seed 1` ve `--seed 2` ekleyerek tekrar
çalıştırın. Sonuçlar `<model>_s1`, `<model>_s2` adıyla ayrı kaydedilir ve 12. adım
ortalama ± standart sapma tablosunu otomatik üretir.

## Demo

```powershell
streamlit run demo/app.py
```

Tarayıcıda görüntü veya video yükleyip sonucu görebilirsiniz. Komut satırından:

```powershell
python src/pipeline.py resim.jpg --out sonuc.jpg
python src/video_demo.py --source yol_videosu.mp4 --out sonuc.mp4
python src/video_demo.py --source 0
```

Son komut webcam'i kullanır.

## Türk levhaları deneyi

**Sentetik (Wikimedia çizimleriyle, yapıldı):** Sonuçlar raporun 7. bölümünde. Tekrar
üretmek için:

```powershell
python src/download_turkish_signs.py
python src/make_turkish_synthetic.py
python src/evaluate_turkish.py --dir data/turkiye_sentetik/test --train-dir data/turkiye_sentetik/egitim --finetune --out outputs/turkiye_sentetik
python src/plot_turkish_differences.py
```

İlk komut Türk levhası çizimlerini indirir (2,4 MB, CC BY-SA 4.0). İkincisi 40 sınıf için
1 600 test ve 1 600 eğitim görüntüsü üretir. Üçüncüsü ölçüm ve ince ayarı yapar, dördüncüsü
karşılaştırma grafiğini çizer.

**Gerçek fotoğraflarla:**
1. Levha fotoğraflarını sınıf numarasına göre klasörlere koyun: `data/turkiye/14/dur1.jpg`
   (numaralar [src/classes.py](src/classes.py) dosyasında).
2. `python src/evaluate_turkish.py --finetune` modelleri ölçer, ardından fotoğrafların
   yarısıyla ince ayar yapıp diğer yarısında karşılaştırır.

Tam sahne fotoğrafları için `--detect` ekleyin, levha önce YOLO ile bulunur.

## Klasör yapısı

```
src/
  classes.py            43 sınıfın Türkçe adları ve kategorileri
  download_data.py      GTSRB indirme
  analyze_data.py       keşifsel veri analizi
  preprocess.py         kırpma, CLAHE, önbellek, iz bazlı doğrulama bölümü
  models.py             CNN ve ResNet18
  train_classifier.py   sınıflandırıcı eğitimi ve testi
  classic_baseline.py   HOG + HSV + SVM, HSV renk maskeleri
  prepare_gtsdb.py      tespit veri seti
  train_detector.py     YOLOv8 eğitimi
  pipeline.py           uçtan uca sistem
  evaluate_pipeline.py  sistem karşılaştırması
  download_turkish_signs.py  Wikimedia'dan Türk levhası çizimleri
  make_turkish_synthetic.py  sentetik Türk levhası test/eğitim seti
  evaluate_turkish.py   Türk levhaları deneyi (sentetik veya gerçek fotoğraf)
  plot_turkish_differences.py
  video_demo.py         video / webcam
  make_report_figures.py
  tracking.py           videoda levha takibi, oylama, adet sayımı
  mine_video_tracks.py  videodan levha adaylarını toplama (sert negatif madenciliği)
  build_reject_data.py  'Levha değil' ve 'Tanınmayan levha' eğitim verisi
  evaluate_video_tracks.py  etiketli video izlerinde model karşılaştırması
demo/app.py             Streamlit arayüzü (tarayıcı)
desktop/
  app_gui.py            masaüstü uygulaması
  launcher.py           YolIsaretiTanima.exe'nin kaynağı (paket kontrolü ve kurulum)
  storage.py            tarama kayıtları (SQLite, CSV)
  build_exe.py          exe derleme
YolIsaretiTanima.exe    çift tıklayarak çalıştırın
docs/RAPOR.md           proje raporu
```

## Veri setleri

- **GTSRB**: German Traffic Sign Recognition Benchmark. Stallkamp ve diğerleri, IJCNN 2011.
- **GTSDB**: German Traffic Sign Detection Benchmark. Houben ve diğerleri, IJCNN 2013.
