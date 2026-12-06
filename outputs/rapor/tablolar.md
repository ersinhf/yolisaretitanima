# Rapor tabloları (otomatik üretildi)

## Sınıflandırma (GTSRB test, 12630 görüntü)

| Model | Giriş | Parametre | Doğrulama doğr. | Test doğr. | Makro F1 | Hatalı / 12630 | Eğitim süresi | Çıkarım (ms/görüntü) |
|---|---|---|---|---|---|---|---|---|
| HOG + HSV + SVM (klasik) | 48 px | 926 öznitelik | %91.50 | **%90.32** | 0.8778 | 1222 | 16 sn* | 0.40 |
| CNN | 48 px | 0.33 M | %99.72 | **%99.12** | 0.9869 | 111 | 151 sn | 0.64 |
| CNN + CLAHE | 48 px | 0.33 M | %99.83 | **%99.11** | 0.9852 | 112 | 158 sn | 0.66 |
| ResNet18 | 112 px | 11.20 M | %99.91 | **%99.24** | 0.9911 | 96 | 190 sn | 1.88 |
| ResNet18 + CLAHE | 112 px | 11.20 M | %99.77 | **%99.52** | 0.9933 | 61 | 196 sn | 1.71 |

\* HOG için süre öznitelik çıkarma süresidir. CNN/ResNet çıkarım süresi GPU'da, batch=1, FP16.

## Tekrarlanabilirlik (farklı rastgele tohumlar)

| Model | Tekrar sayısı | Test doğruluğu (ort. ± std) | Hata sayısı (her tekrar) |
|---|---|---|---|
| CNN | 3 | %98.96 ± 0.22 | 111, 119, 163 |
| CNN + CLAHE | 3 | %99.17 ± 0.06 | 112, 107, 96 |
| ResNet18 | 3 | %99.46 ± 0.20 | 96, 65, 45 |
| ResNet18 + CLAHE | 3 | %99.38 ± 0.13 | 61, 92, 82 |

## Kategoriye göre hata oranı

| Kategori | HOG + HSV + SVM (klasik) | CNN + CLAHE | ResNet18 |
|---|---|---|---|
| Hız sınırı | %12.18 | %0.48 | %0.72 |
| Yasaklama | %3.92 | %0.70 | %0.32 |
| Yasak sonu | %28.06 | %5.83 | %1.11 |
| Tehlike uyarısı | %16.99 | %1.36 | %1.51 |
| Mecburi yön | %3.11 | %0.56 | %0.45 |
| Öncelik | %0.65 | %0.60 | %0.36 |

## Tespit (GTSDB test, 300 görüntü)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv8s tek sınıf (levha var/yok) | 0.986 | 0.977 | **0.986** | 0.865 |
| YOLOv8s 43 sınıf | 0.794 | 0.584 | **0.673** | 0.603 |

## Uçtan uca sistem (GTSDB test, 300 görüntü)

| Sistem | mAP@0.5 | Precision | Recall | F1 | Doğru / gerçek levha | ms/görüntü |
|---|---|---|---|---|---|---|
| YOLOv8 tek aşamalı (43 sınıf) | **0.620** | 0.852 | 0.751 | 0.798 | 271 / 361 | 8.7 |
| YOLOv8 + CNN | **0.983** | 1.000 | 0.975 | 0.987 | 352 / 361 | 10.9 |
| YOLOv8 + CNN + CLAHE | **0.982** | 1.000 | 0.975 | 0.987 | 352 / 361 | 11.1 |
| YOLOv8 + ResNet18 | **0.982** | 0.989 | 0.981 | 0.985 | 354 / 361 | 12.4 |
| YOLOv8 + ResNet18 + CLAHE | **0.983** | 0.992 | 0.986 | 0.989 | 356 / 361 | 12.7 |
| Yalnızca tespit (sınıfsız) | **0.990** | 0.939 | 0.986 | 0.962 | 356 / 361 | - |

Precision, recall ve F1 toplam güven ≥ 0.5 eşiğinde, IoU ≥ 0.5 ve doğru sınıf şartıyla hesaplanmıştır.
