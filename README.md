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
python src/prepare_ttlr.py                    # data/ttlr_v2/ham/: TTLR v2 (train/, test/, *.csv)
python src/train_detector.py --data data/det_tr_ttlr.yaml --name yolo_1cls_tr_ttlr --weights models/yolo_1cls_tr.pt --epochs 20 --extra-test data/ttlr_v2/test.yaml
python src/build_reject_data.py --tr
python src/build_turkish_data.py
python src/train_classifier.py --model resnet18 --tr
```

**Gerçek fotoğrafı az olan levhalar (MTSD ve DFG):** 166 sınıfın 119'unda hiç gerçek Türk fotoğrafı
yoktu. Bu sınıflar için Türk levhasıyla aynı görünen yabancı levhalar eklendi. Eşleştirme
`src/external_mapping.py` dosyasında; her sınıf Türk çizimi ve gerçek Türk fotoğraflarıyla tek tek
karşılaştırıldı. Farklı görünen sürümler alınmadı: tek tümsekli kasis, kırmızı haçlı ilk yardım,
mavi otoyol levhası gibi. MTSD'nin yalnızca gerekli görüntüleri, zip'in tamamı indirilmeden çekilir:

```powershell
python src/dfg_crops.py                       # data/dfg/: etiket/ ve indir/JPEGImages.tar.bz2
$env:MTSD_URLS = "train0=<bağlantı>`ntrain1=<bağlantı>`ntrain2=<bağlantı>`nval=<bağlantı>"
python src/mtsd_fetch.py --cap 150            # sınıf başına en fazla 150 levha
python src/mtsd_crops.py
python src/ttlr_crops.py                      # TTLR ışık kesitleri (yeni tespit modelinin kutularıyla)
python src/build_turkish_data.py --dis --ttlr # önbellek: data/cache/tr_dis_ttlr_*
python src/train_classifier.py --model resnet18 --tr --tr-cache tr_dis_ttlr
python src/build_prototypes.py resnet18_ret_tr tr_dis_ttlr
```

TTLR ışık kesitleri eklenince yakın ve büyük ışıklarda "levha değil" diye elenen ışık sayısı TTLR testinde
141 ışıkta 24'ten 4'e indi, doğru renk 116'dan 135'e çıktı.

Daha önce hiç gerçek fotoğrafı olmayan sınıflarda, eğitimde kullanılmamış MTSD görüntüleri üzerinde
doğruluk %55'ten %93'e çıktı. Bu görüntüler eğitimdeki MTSD verisiyle aynı kaynaktan geldiği için
oran biraz iyimser. İstanbul videosunda görünen yanlış tespit sayısı 6'dan 3'e indi.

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
- **DFG Traffic Sign Dataset** (Slovenya): Tabernik ve Skočaj, IEEE T-ITS 2019. CC BY-NC-SA 4.0.
- **Mapillary Traffic Sign Dataset** (MTSD): Ertler ve diğerleri, ECCV 2020. Araştırma sürümü, ticari olmayan kullanım.
- **TTLR** Türk trafik ışığı veri seti (v2): Kılıç ve Aydın, Traitement du Signal 39(5), 2022. Tespit modeli
  (`yolo_1cls_tr_ttlr`) ve sınıflandırıcının ışık sınıfları için. `light_*.jpg` dizisinin etiketleri görüntülerle
  uyuşmadığı için sınıflandırıcıda kullanılmadı.

Bu iki veri seti ticari kullanıma izin vermediği için, onlarla eğitilen sınıflandırıcı modeli
(`resnet18_ret_tr`) yalnızca eğitim ve araştırma amaçlı kullanılabilir.

## Ekran görüntüleri

![Uygulama: hız sınırı ve yol çalışması levhaları](docs/ekran/uygulama_1.jpg)

![Uygulama: hız sınırı ve kamyonlar için geçme yasağı levhaları](docs/ekran/uygulama_2.jpg)
