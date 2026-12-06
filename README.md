# Yol İşareti Tanıma

Trafik levhalarını ve trafik ışıklarını görüntüde bulan ve sınıflandıran iki aşamalı bir sistem.
Görüntü İşleme dersi projesi. Kullanılan yöntemler: CNN, YOLOv8, ResNet.

```
Kamera / video karesi
   │
   ├─ 1. Tespit:          YOLOv8s (tek sınıf "levha")       → kutular
   ├─ 2. Ön işleme:       kırpma, yeniden boyutlandırma, (isteğe bağlı) CLAHE
   └─ 3. Sınıflandırma:   ResNet18 (112 px) → 166 sınıf (levhalar + trafik ışığı renkleri)
```

Ayrıntılı sonuçlar ve yorumlar: [docs/RAPOR.md](docs/RAPOR.md)

## Özet sonuçlar

| | Sonuç |
|---|---|
| Sınıflandırma, GTSRB test (3 tekrar ort.) | ResNet18 **%99,46**, CNN+CLAHE %99,17, klasik HOG+SVM %90,32 |
| Levha tespiti, GTSDB test | YOLOv8s **mAP@0.5 = 0,986** |
| Uçtan uca, GTSDB test | İki aşamalı **mAP@0.5 = 0,98**, tek aşamalı 43 sınıflı YOLO 0,62 |
| Türk sahnelerinde tespit | Roboflow testi recall 0,10 → **0,96**, ETÜ testi recall 0,40 → **0,79** |
| Trafik ışığı | Roboflow testinde ışıkların %92'si bulunuyor, renk doğruluğu %98 |
| Hız (orta sınıf bir NVIDIA GPU, 1360×800) | ~12 ms/kare, video demosu 55 FPS |

## Masaüstü uygulaması

1. [Releases](../../releases) sayfasından `YolIsaretiTanima.exe` ve `modeller.zip` dosyalarını indirin.
2. Depoyu indirin (Code → Download ZIP) ve açın. Exe'yi proje klasörüne, `modeller.zip` içindekileri
   `models/` klasörüne koyun.
3. Exe'ye çift tıklayın. İlk açılışta Python paketlerini (PyTorch, Ultralytics, OpenCV…) onayınızla
   kurar (1-4 GB). NVIDIA ekran kartı varsa CUDA'lı sürüm kurulur.

Gereksinimler: Windows 10/11 ve Python 3.10+. Exe, `src/`, `desktop/`, `models/` ve
`requirements.txt` ile aynı klasörde olmalıdır. Windows SmartScreen imzasız exe için uyarı
verebilir: "Ek bilgi → Yine de çalıştır". Exe'nin kaynağı `desktop/launcher.py`, yeniden derlemek
için `python desktop/build_exe.py`.

**Özellikler**
- Fotoğraf, klasör, video ve kamera ile tanıma. Videoda duraklatma, atlama ve zaman çubuğu var.
- Levhalar kareler boyunca takip edilir (ByteTrack) ve her levha bir kez sayılır.
- Her levhanın en net karesi galeride gösterilir. Sağ tık ile "Yanlış tespit" ya da
  "Levhayı etiketle…" işaretlenir ve bu geri bildirimlerle model uygulamadan yeniden eğitilebilir.
- Trafik ışıklarının rengi (kırmızı/sarı/yeşil) kutu renginde gösterilir.
- Tüm taramalar `kayitlar/` klasöründe saklanır ve CSV olarak Excel'e aktarılabilir.

## Kurulum (kaynak koddan)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> Proje çok uzun bir klasör yolundaysa PyTorch `WinError 206` hatası verebilir. Sanal ortamı
> kısa bir yolda oluşturun, örneğin `python -m venv C:\venvs\yol-isareti`.

## Eğitim ve değerlendirme

| Adım | Komut | Ne yapar |
|---|---|---|
| 1 | `python src/download_data.py` | GTSRB'yi indirir |
| 2 | `python src/analyze_data.py` | Veri analizi grafikleri → `outputs/eda/` |
| 3 | `python src/train_classifier.py --model resnet18` | ResNet18 (`--model cnn`, `--clahe` ile diğerleri) |
| 4 | `python src/classic_baseline.py` | Klasik yöntem: HOG + HSV + SVM |
| 5 | `python src/prepare_gtsdb.py` | GTSDB'yi indirir, YOLO formatına çevirir |
| 6 | `python src/train_detector.py --variant 1cls` | YOLOv8 levha tespiti |
| 7 | `python src/evaluate_pipeline.py` | Uçtan uca karşılaştırma → `outputs/pipeline/` |
| 8 | `python src/make_report_figures.py` | Rapor tabloları ve grafikleri → `outputs/rapor/` |

**Türk levhaları ve trafik ışıkları (166 sınıf):** Roboflow "Trafik işaretleri veriseti"
`data/roboflow_tr/` klasörüne, ETÜ Trafik Levhaları Veri Kümesi `data/etu_tr/` klasörüne açılır:

```powershell
python src/prepare_detector_tr.py
python src/train_detector.py --data data/det_tr/data.yaml --name yolo_1cls_tr --weights models/yolo_1cls.pt --epochs 20
python src/build_reject_data.py --tr
python src/build_turkish_data.py
python src/train_classifier.py --model resnet18 --tr
```

**Komut satırından tanıma:**

```powershell
python src/pipeline.py resim.jpg --out sonuc.jpg
python src/video_demo.py --source yol_videosu.mp4 --out sonuc.mp4
streamlit run demo/app.py
```

## Klasör yapısı

```
src/        veri hazırlama, eğitim, değerlendirme, pipeline.py (uçtan uca sistem), tracking.py (takip)
desktop/    masaüstü uygulaması (app_gui.py) ve exe başlatıcısı (launcher.py)
demo/       Streamlit arayüzü
docs/       proje raporu
outputs/    rapordaki grafikler ve sonuç dosyaları
```

## Veri setleri

- **GTSRB**: German Traffic Sign Recognition Benchmark. Stallkamp ve diğerleri, IJCNN 2011.
- **GTSDB**: German Traffic Sign Detection Benchmark. Houben ve diğerleri, IJCNN 2013.
- **Roboflow** "Trafik işaretleri veriseti" ve **ETÜ** Trafik Levhaları Veri Kümesi (Türk levhaları).
- Türk levhası çizimleri: Wikimedia Commons (CC BY-SA 4.0).

## Ekran görüntüleri

![Uygulama: hız sınırı ve yol çalışması levhaları](docs/ekran/uygulama_1.jpg)

![Uygulama: hız sınırı ve kamyonlar için geçme yasağı levhaları](docs/ekran/uygulama_2.jpg)
