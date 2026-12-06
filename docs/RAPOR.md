# Yol İşareti Tanıma: Proje Raporu

**Ders:** Görüntü İşleme
**Konu:** Trafik levhalarını tanıyıp sınıflandıran görüntü işleme uygulaması
**Yöntemler:** CNN, YOLOv8, ResNet
**Uygulama alanı:** Sürücü destek sistemleri, otonom sürüş

---

## 1. Giriş

Sürücü destek sistemleri (ADAS) ve otonom araçlar, yoldaki trafik levhalarını gerçek zamanlı ve
güvenilir biçimde tanımak zorundadır. Hız sınırını kaçıran bir araç ceza alır. "Dur" levhasını
kaçıran bir araç kazaya yol açabilir. Bu projede kamera görüntüsünden levhaları bulan ve hangi
levha olduklarını söyleyen iki aşamalı bir sistem geliştirdik.

Problem iki alt probleme ayrılıyor:

1. **Tespit (detection):** Büyük bir sahne görüntüsünde levhalar nerede? Levhalar görüntünün
   çok küçük bir kısmını kaplar. Test setimizde levhaların medyan boyutu yaklaşık 35 pikseldir,
   görüntü ise 1360×800 pikseldir.
2. **Sınıflandırma (classification):** Bulunan levha hangisi? 43 sınıf var ve bazıları birbirine
   çok benziyor, örneğin "Hız sınırı 30" ile "Hız sınırı 80".

## 2. Veri setleri

| Veri seti | Amaç | İçerik |
|---|---|---|
| GTSRB | Sınıflandırma | 43 sınıf, 26 640 eğitim ve 12 630 test görüntüsü (kırpılmış levhalar) |
| GTSDB | Tespit | 900 sahne görüntüsü (1360×800), 1 213 levha kutusu, aynı 43 sınıf |

Türkiye, Viyana Trafik İşaretleri Sözleşmesi'ne taraf olduğu için levhaların şekil, renk ve
sembolleri büyük ölçüde Almanya'dakilerle aynıdır. "Dur" levhasının yazısı, bazı rakam yazı
tipleri ve birkaç piktogram farklıdır. Bu farkın etkisini ölçmek için ayrı bir deney
tasarladık (Bölüm 7).

### 2.1 Keşifsel veri analizi (GTSRB)

| Özellik | Değer |
|---|---|
| Eğitim / test görüntüsü | 26 640 / 12 630 |
| Eğitimdeki iz (fiziksel levha) sayısı | 888 (iz başına 30 kare) |
| En az örnekli sınıf | Hız sınırı 20 (150 görüntü) |
| En çok örnekli sınıf | Hız sınırı 30 ve 50 (1 500 görüntü) |
| Sınıf dengesizliği | 10 kat |
| Görüntü boyutu (medyan) | 43 × 43 piksel (en küçük 25, en büyük 243) |
| Çok karanlık görüntüler (ortalama parlaklık < 40) | %22,1 |

![Sınıf dağılımı](../outputs/eda/1_sinif_dagilimi.png)

![Her sınıftan bir örnek](../outputs/eda/2_ornekler.png)

Analizden çıkan üç sonuç yöntem seçimlerimizi belirledi:
1. **Görüntülerin beşte biri çok karanlık.** Kontrast iyileştirmeyi denemek için bu bir gerekçe (Bölüm 3.2).
2. **Görüntüler küçük** (medyan 43 piksel). CNN için 48×48 giriş yeterli. ResNet18 ImageNet'te 224 piksel ile eğitildiği için ona 112×112 verildi.
3. **Sınıflar 10 kata kadar dengesiz.** Bu yüzden yalnızca doğruluk değil, her sınıfa eşit ağırlık veren **makro F1** de raporlandı. Test setindeki dağılım eğitimle neredeyse aynı (korelasyon 0,999).

![Parlaklık dağılımı](../outputs/eda/4_parlaklik.png)

**GTSDB:** Levha boyutları 16 ile 128 piksel arasında, medyan 38 piksel. 1360×800'lük bir
görüntüde bu, görüntü alanının yaklaşık binde birine denk gelir. Tespit görevini zorlaştıran
temel etken bu küçüklüktür.

## 3. Görüntü işleme ve ön işleme

### 3.1 Kırpma
GTSRB görüntüleri levhanın etrafında yaklaşık %10 kenar payıyla gelir. Her görüntü,
veri setindeki ROI (ilgi bölgesi) koordinatlarıyla kırpılır. YOLO'nun bulduğu kutular da
sıkı (kenar paysız) olduğundan, eğitim ve kullanım koşulları birbiriyle uyumlu olur.

### 3.2 Kontrast iyileştirme: histogram eşitleme ve CLAHE
Veri setindeki görüntülerin önemli bir kısmı çok karanlıktır (Bölüm 2'deki parlaklık grafiği).
İki yöntemi karşılaştırdık:

- **Global histogram eşitleme:** Görüntünün tüm parlaklık histogramını yayar. Karanlık
  görüntülerde gürültüyü de büyütür ve bazı bölgeleri aşırı parlatır.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization):** Görüntüyü 4×4 bölgeye ayırır ve
  her bölgede ayrı eşitleme yapar. Kontrast artışını bir kırpma sınırıyla (clip) kısıtladığı
  için gürültüyü aşırı büyütmez. Yalnızca LAB renk uzayının **L (parlaklık)** kanalına
  uygulanır, böylece levhanın rengi (kırmızı, mavi) bozulmaz.

![Ön işleme karşılaştırması](../outputs/eda/5_on_isleme.png)

**Parametre seçimi.** OpenCV'de kırpma sınırı, bir bölgedeki *ortalama* histogram yüksekliğine
göre hesaplanır. 48×48 bir görüntü 4×4 bölgeye ayrılınca her bölgede yalnızca 144 piksel kalır.
Bu durumda yaygın kullanılan `clip=2` ayarı çok karanlık görüntülerde neredeyse hiçbir şey
yapmaz. Farklı değerleri karanlık ve parlak örneklerde karşılaştırdık. `clip=8`, karanlık
levhaların sembollerini belirginleştirirken parlak levhaların renklerini korudu. `clip=16`
en karanlık görüntüleri daha da aydınlattı, fakat arka plandaki gürültü (grenlenme) belirgin
hale geldi. Bu yüzden ikisi arasındaki dengeyi gözeterek `clip=8` seçildi. Ayrıca CLAHE, görüntü **önce sabit boyuta getirildikten sonra** uygulanır.
Böylece her bölge her görüntüde aynı piksel sayısını kapsar.

![CLAHE parametre karşılaştırması](../outputs/eda/6_clahe_parametre.png)

### 3.3 Renk uzayları ve HSV eşikleme
Klasik yaklaşımda levhalar renkleriyle bulunur. RGB'de renk ile parlaklık birbirine karışır.
HSV'de ise **ton (hue)** ayrı bir kanaldır, bu yüzden ışık değişse bile "kırmızı" aynı ton
aralığında kalır. Kırmızı, ton ekseninin iki ucunda yer alır (0-10 ve 160-180), bu yüzden iki
eşik birleştirilir. Ardından morfolojik açma ile küçük gürültüler temizlenir.

![HSV renk maskeleri](../outputs/classification/hog_svm/renk_maskesi.png)

### 3.4 Veri artırma (data augmentation)
Eğitim sırasında her görüntüye GPU üzerinde rastgele şu dönüşümler uygulanır: ±15° döndürme,
%90-110 ölçekleme, hafif eğme (shear), ±%10 kaydırma, ±%30 parlaklık ve kontrast değişimi.

**Yatay çevirme bilerek kullanılmadı.** Çevrilen bir "sağa mecburi yön" levhası "sola mecburi
yön" levhasına dönüşür ve etiket yanlış olur. Aynı nedenle YOLOv8'in varsayılan `fliplr=0.5`
ayarı `0.0` yapıldı.

### 3.5 Veri sızıntısını önleme: iz bazlı doğrulama bölümü
GTSRB eğitim seti, her fiziksel levhanın **30 ardışık video karesinden** oluşan "izlerden"
(track) meydana gelir. Görüntüler rastgele bölünürse neredeyse aynı kareler hem eğitime hem
doğrulamaya düşer ve doğrulama başarısı gerçekte olduğundan yüksek görünür. Bu yüzden
doğrulama seti, her sınıfın izlerinin %20'si **bütün olarak** ayrılarak oluşturuldu.

## 4. Yöntemler

### 4.1 Klasik karşılaştırma: HOG + HSV + SVM
Derin öğrenmenin katkısını görebilmek için önce klasik bir yöntem kurduk:
- **HOG (Histogram of Oriented Gradients):** 48×48 gri görüntü 8×8 piksellik hücrelere
  bölünür. Her hücrede kenar yönlerinin 9 aralıklı histogramı çıkarılır ve 16×16 bloklarda
  normalize edilir. Sonuç 900 boyutlu bir şekil tanımlayıcısıdır.
- **HSV renk histogramı:** 18 ton ve 8 doygunluk aralığı (26 boyut).
- **Doğrusal SVM:** Bu 926 boyutlu öznitelikler üzerinde eğitilir. C parametresi doğrulama
  setiyle seçildi.

### 4.2 Sıfırdan CNN
48×48 RGB giriş alan, 3 evrişim bloğundan oluşan bir ağ. Her blok
Conv-BN-ReLU-Conv-BN-ReLU-MaxPool katmanlarından oluşur, kanal sayıları 32 → 64 → 128.
Ardından global ortalama havuzlama, 256 nöronlu tam bağlı katman ve dropout gelir.
Toplam 331 531 parametre içerir (yaklaşık 0.33 milyon).

- **Batch Normalization** eğitimi hızlandırır ve kararlı hale getirir.
- **Global ortalama havuzlama**, büyük bir tam bağlı katmana gerek bırakmadığı için
  aşırı öğrenmeyi azaltır.

### 4.3 ResNet18 (transfer learning)
ImageNet'te (1.2 milyon görüntü, 1000 sınıf) önceden eğitilmiş ResNet18'in son katmanı
43 çıkışlı yeni bir katmanla değiştirildi ve tüm ağ ince ayarlandı (fine-tuning).
ResNet'in **artık bağlantıları (residual/skip connections)** derin ağlarda gradyanın
kaybolmasını önler. Önceden öğrenilmiş kenar, doku ve şekil filtreleri de az veriyle
yüksek başarıya ulaşmayı sağlar. Giriş boyutu 112×112, parametre sayısı yaklaşık 11.2 milyondur.

**Ortak eğitim ayarları:** AdamW (weight decay 5e-4), OneCycle öğrenme oranı, etiket
yumuşatma (label smoothing 0.1), karma hassasiyet (FP16), batch 128.
CNN için 30 epoch ve lr=2e-3, ResNet18 için 15 epoch ve lr=1e-3 kullanıldı.
Test için doğrulama başarısı en yüksek epoch'un ağırlıkları alındı.

### 4.4 YOLOv8 ile tespit
YOLO (You Only Look Once), görüntüyü tek bir ileri geçişte işleyip kutuları ve sınıfları
birlikte tahmin eden tek aşamalı bir dedektördür. COCO'da önceden eğitilmiş **YOLOv8s**
modeli GTSDB üzerinde ince ayarlandı:
- **Görüntü boyutu 1280:** Levhalar çok küçük olduğundan, YOLO'nun varsayılanı olan 640 piksel
  küçük levhaların birkaç piksele inmesine yol açar.
- **Mosaic artırma:** 4 görüntü birleştirilerek tek bir eğitim görüntüsü yapılır. Bu,
  yalnızca 540 eğitim görüntüsü olan küçük bir veri seti için önemlidir.
- İki sürüm eğitildi: **tek sınıf** ("levha var") ve **43 sınıf**.

### 4.5 İki aşamalı sistem
```
Görüntü → YOLOv8 (tek sınıf) → kutular → kırp → yeniden boyutlandır → [CLAHE] → CNN veya ResNet18 → levha adı
```
Toplam güven = tespit güveni × sınıflandırma güveni. CLAHE adımı isteğe bağlıdır ve hangi
sınıflandırıcıyla eğitildiyse onunla kullanılır (Bölüm 5.1'deki karşılaştırma).

**Neden iki aşama?** GTSDB'de 43 sınıf için yalnızca 852 eğitim kutusu (doğrulama dahil)
vardır ve 9 sınıfta bu sayı 5'in altındadır. Tek aşamalı bir YOLO, 43 sınıfı bu kadar az örnekle
öğrenmekte zorlanır. İki aşamalı sistemde ise görevler ayrılır: YOLO yalnızca "levha nerede?"
sorusunu öğrenir ve bu soru için 850 örnek yeterlidir. Sınıflandırıcı ise 26 bin GTSRB
görüntüsünden öğrenir.

## 5. Sonuçlar

Tüm deneyler tek bir orta sınıf NVIDIA ekran kartı (12 GB) üzerinde yapıldı. Test setleri eğitim ve model
seçimi sırasında hiç kullanılmadı. Model ve ayar seçimleri yalnızca doğrulama setine göre yapıldı.

### 5.1 Sınıflandırma (GTSRB test seti, 12 630 görüntü)

| Model | Giriş | Parametre | Test doğruluğu | Makro F1 | Hatalı | Eğitim süresi | Çıkarım |
|---|---|---|---|---|---|---|---|
| HOG + HSV + SVM (klasik) | 48 px | 926 öznitelik | %90,32 | 0,878 | 1 222 | 16 sn* | 0,40 ms |
| CNN | 48 px | 0,33 M | %99,12 | 0,987 | 111 | 2,5 dk | 0,64 ms |
| CNN + CLAHE | 48 px | 0,33 M | %99,11 | 0,985 | 112 | 2,6 dk | 0,66 ms |
| ResNet18 | 112 px | 11,2 M | %99,24 | 0,991 | 96 | 3,2 dk | 1,88 ms |
| ResNet18 + CLAHE | 112 px | 11,2 M | %99,52 | 0,993 | 61 | 3,3 dk | 1,71 ms |

\* HOG için öznitelik çıkarma süresi. Çıkarım süreleri tek görüntü içindir. CNN ve ResNet
GPU'da FP16 ile, HOG+SVM CPU'da ölçüldü. Tablo, ilk eğitim turunun (tohum 42) sonuçlarıdır.

**Tekrarlanabilirlik.** Derin ağların sonucu rastgele başlangıç ağırlıklarına ve veri
artırmanın rastgeleliğine bağlıdır. Yukarıdaki tabloda CNN ile CNN+CLAHE arasında yalnızca
1 hata, ResNet18 ile ResNet18+CLAHE arasında ise 35 hata fark vardı. Bu farkların gerçek olup
olmadığını görmek için her derin modeli **üç farklı rastgele tohumla** eğittik. Doğrulama
bölümü üç tekrarda da aynı tutuldu.

| Model | Test doğruluğu (ort. ± std) | Hata sayısı (3 tekrar) |
|---|---|---|
| CNN | %98,96 ± 0,22 | 111, 119, 163 |
| CNN + CLAHE | %99,17 ± 0,06 | 112, 107, 96 |
| ResNet18 | **%99,46 ± 0,20** | 96, 65, 45 |
| ResNet18 + CLAHE | %99,38 ± 0,13 | 61, 92, 82 |

![Hata oranları](../outputs/rapor/hata_orani.png)

Tekrarlar ilk izlenimi değiştirdi:
- **CLAHE, sıfırdan eğitilen CNN'e yardım ediyor.** Ortalama hata 131'den 105'e düştü ve
  sonuçlar çok daha kararlı hale geldi (standart sapma 0,22'den 0,06'ya indi). Ancak üç
  tekrarlık örneklem küçük ve iki dağılım kısmen örtüşüyor: CNN'in en iyi tekrarı (111 hata),
  CNN+CLAHE'nin en kötü tekrarıyla (112 hata) neredeyse aynı. Bu yüzden bu farkı "tutarlı bir
  eğilim" olarak yorumluyoruz, kesin bir sonuç olarak değil.
- **CLAHE, ResNet18'e belirgin bir katkı yapmıyor.** Tek denemede görülen 35 hatalık fark
  rastlantıydı. Ortalamalar (69 ve 78 hata) tekrarlar arasındaki dalgalanmanın içinde kalıyor.
  Olası açıklama şu: ImageNet'te önceden eğitilmiş ResNet, milyonlarca farklı ışık koşulundaki
  görüntüden aydınlanma değişimlerine dayanıklı filtreler öğrenmiş. Az parametreli ve sıfırdan
  eğitilen CNN ise bu dayanıklılığı yalnızca 21 bin görüntüden öğrenmek zorunda. Görüntü
  işlemeyle yapılan normalizasyon, onun işini kolaylaştırıyor.
- **Tek bir eğitim çalışmasına bakarak "A, B'den iyi" demek yanıltıcı olabilir.** Bu projenin
  metodolojik açıdan en öğretici sonucu bu oldu.

Uçtan uca sistemde varsayılan sınıflandırıcı olarak, doğrulama başarısı en yüksek olan
**ResNet18 (CLAHE'siz)** seçildi (doğrulama %99,91).

**Kategoriye göre hata.** Her model ailesinden doğrulamaya göre en iyi ayar karşılaştırıldı:

| Kategori | HOG + HSV + SVM | CNN + CLAHE | ResNet18 |
|---|---|---|---|
| Hız sınırı | %12,18 | %0,48 | %0,72 |
| Yasaklama | %3,92 | %0,70 | %0,32 |
| Yasak sonu | %28,06 | %5,83 | %1,11 |
| Tehlike uyarısı | %16,99 | %1,36 | %1,51 |
| Mecburi yön | %3,11 | %0,56 | %0,45 |
| Öncelik | %0,65 | %0,60 | %0,36 |

![Kategoriye göre hata](../outputs/rapor/kategori_hata.png)

- Klasik yöntem, renk ve dış şekil bakımından ayırt edici olan kategorilerde (öncelik, mecburi
  yön, yasaklama) fena değil. **Aynı şekil ve renkteki levhaları içindeki küçük sembol veya
  rakamla ayırmak gerektiğinde** ise çöküyor: hız sınırlarında %12, tehlike uyarılarında %17
  hata. HOG'un 8×8 hücreleri "60" ile "80"in farkını yakalayacak kadar ince değil.
- "Yasak sonu" levhaları (gri, üzeri çizgili) her model için en zor kategori. Bunlar en az
  örneğe sahip kategori (840 görüntü) ve görsel olarak soluk levhalar.

**Hata analizi.** En sık yapılan karışıklıklar:

| CNN (tohum 42) | Sayı | ResNet18 + CLAHE (tohum 42) | Sayı |
|---|---|---|---|
| Kasisli yol → Yol çalışması | 29 | Kasisli yol → Yol çalışması | 9 |
| Tehlikeli devamlı virajlar → Kaygan yol | 14 | Gizli buzlanma → Kavşakta ana yol | 6 |
| Hız sınırı 120 → Hız sınırı 80 | 12 | Işıklı işaret cihazı → Yol çalışması | 5 |
| Girişi olmayan yol → Hız sınırı 100 | 8 | Hız sınırı 60 → Hız sınırı 80 | 5 |

![Yanlış sınıflandırılan örnekler](../outputs/classification/resnet18_clahe/hatalar.png)

Karışıklıkların hepsi akla yatkın. "Kasisli yol" ile "Yol çalışması" levhalarının ikisi de
altında koyu şekiller bulunan kırmızı çerçeveli birer üçgen. 60, 80 ve 120 ise yalnızca
rakamla ayrılıyor. Yanlış sınıflandırılan görüntülerin büyük çoğunluğu **aşırı düşük
çözünürlüklü, hareketten bulanık ya da kısmen kesik**. Bu görüntülerin önemli bir kısmında
doğru sınıfı bir insanın bile söylemesi zor.

### 5.2 Tespit (GTSDB test seti, 300 görüntü, 361 levha)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Eğitim |
|---|---|---|---|---|---|
| YOLOv8s tek sınıf ("levha") | 0,986 | 0,977 | **0,986** | 0,865 | 69 epoch, 17 dk |
| YOLOv8s 43 sınıf | 0,794 | 0,584 | **0,673** | 0,603 | 82 epoch, 19 dk |

İki model de erken durdurmayla bitti: doğrulama başarısı 40 epoch boyunca artmayınca eğitim
kesildi. Aynı mimari ve aynı görüntülerle eğitilen iki model arasındaki tek fark sınıf sayısı.
Buna rağmen 43 sınıflı modelin recall'u 0,98'den 0,58'e düşüyor. Model, eğitimde birkaç kez
gördüğü sınıflardaki levhaları ya hiç bulamıyor ya da yanlış sınıflandırıyor.

### 5.3 Uçtan uca sistem (GTSDB test seti)

Bir tahminin doğru sayılması için, gerçek levhayla **IoU ≥ 0,5** örtüşmesi ve **sınıfının da
doğru olması** gerekir. mAP bu tanımla, kendi yazdığımız değerlendirme koduyla hesaplandı
(all-point interpolasyon). Ultralytics'in kendi değerlendirmesi biraz farklı bir interpolasyon
kullandığı için 43 sınıflı YOLO'nun mAP'i burada 0,620, Bölüm 5.2'de 0,673 çıkıyor.

| Sistem | mAP@0.5 | Precision | Recall | F1 | Doğru / 361 | Süre |
|---|---|---|---|---|---|---|
| YOLOv8 tek aşamalı (43 sınıf) | 0,620 | 0,852 | 0,751 | 0,798 | 271 | 8,7 ms |
| YOLOv8 + CNN | **0,983** | 1,000 | 0,975 | 0,987 | 352 | 10,9 ms |
| YOLOv8 + CNN + CLAHE | 0,982 | 1,000 | 0,975 | 0,987 | 352 | 11,1 ms |
| YOLOv8 + ResNet18 | 0,982 | 0,989 | 0,981 | 0,985 | 354 | 12,4 ms |
| YOLOv8 + ResNet18 + CLAHE | **0,983** | 0,992 | 0,986 | **0,989** | 356 | 12,7 ms |
| *Yalnızca tespit (sınıfsız, üst sınır)* | *0,990* | | *0,986* | | *356* | |

Precision, recall ve F1, toplam güven ≥ 0,5 eşiğinde hesaplandı.

- **İki aşamalı sistem mAP'i 0,62'den 0,98'e çıkarıyor.** Bölüm 4.5'teki tasarım gerekçesi
  doğrulanmış oldu: konum bulmayı az veriyle, sınıflandırmayı çok veriyle öğrenmek, ikisini
  az veriyle birlikte öğrenmekten çok daha iyi sonuç veriyor.
- **Sınıflandırıcılar arasındaki fark burada kayboluyor.** Bütün sistemler 361 levhanın
  352-356'sını doğru buluyor. Sistemin tavanı tespit aşaması: Sınıfı hiç sorulmadan yalnızca
  "levha var mı?" diye bakıldığında da 356 levha bulunuyor. Yani kalan hataların neredeyse
  tamamı, levhanın hiç bulunamamasından kaynaklanıyor, yanlış sınıflandırılmasından değil.
- **Gerçek zamanlı çalışıyor.** 1360×800 bir kare tespit ve sınıflandırma dahil yaklaşık
  12 ms'de işleniyor, bu da saniyede yaklaşık 80 kare demek. Görüntü okuma ve etiket çizimi
  dahil video demosu 55 FPS'te çalıştı. Araç kameraları genellikle 30 FPS ile kayıt yapar.

![Örnek sonuç](../outputs/pipeline/ornek_00746.jpg)

![Karşı ışıkta örnek](../outputs/pipeline/ornek_00780.jpg)

İkinci örnekte güneş tam karşıdan geliyor ve levhalar gölgede kalıyor. Sistem dört levhanın
dördünü de doğru tanıdı.

**Güven değerleri hakkında not:** Sınıflandırıcı güvenleri en fazla %90-91 civarında çıkıyor.
Bu bir hata değil, eğitimde kullanılan **etiket yumuşatmanın** (label smoothing = 0,1) doğal
sonucu. Model, doğru sınıfa %100 yerine yaklaşık %90 vermeyi öğrenir. Bu yöntem aşırı güveni
önler ve genellemeyi iyileştirir.

## 6. Tartışma

**Klasik görüntü işleme ve derin öğrenme.** HOG+SVM, elle tasarlanmış özniteliklerle %90
doğruluğa ulaştı. Bu az değil, ama derin modeller hata sayısını yaklaşık 9 kat (CNN, ortalama
131 hata) ile 18 kat (ResNet18, ortalama 69 hata) arasında azalttı. Derin öğrenme
klasik görüntü işlemeyi gereksiz kılmadı: Kırpma, renk uzayı dönüşümleri, CLAHE ve veri
artırma sistemin parçası olmaya devam ediyor. Değişen, özniteliklerin elle değil veriden
öğrenilmesi. HSV renk maskeleri de bu sınırı somut biçimde gösteriyor. Kırmızı ve mavi
levhaları iyi ışıkta temiz ayırıyorlar, ama soluk ya da karanlık bir levhada (Bölüm 3.3'teki
"Dikkat" örneği) hiçbir şey bulamıyorlar.

**CNN mi, ResNet mi?** ResNet18 ortalamada biraz daha doğru (%99,46'ya karşı CNN+CLAHE ile
%99,17). Buna karşılık 34 kat daha fazla parametreye sahip ve yaklaşık 3 kat daha yavaş.
Uçtan uca sistemde ikisi arasında anlamlı fark kalmadı. Gömülü bir araç bilgisayarında
(örneğin GPU'suz bir sistemde) **CNN+CLAHE** daha mantıklı bir seçim olabilir.

**Neden iki aşama?** Tek aşamalı dedektörler sınıf başına yeterince örnek olduğunda daha
basit ve hızlıdır. Trafik levhalarında ise sınıflar çok, bazı sınıflar nadir. Tespit için
etiketli sahne görüntüsü toplamak pahalıyken, kırpılmış levha görüntüsü toplamak ucuzdur.
İki aşamalı tasarım bu iki farklı veri kaynağını birlikte kullanmamızı sağladı.

## 7. Türk levhaları deneyi (sentetik)

Modellerin hepsi Almanya'dan gelen verilerle eğitildi. Türkiye'deki levhalar Viyana
Sözleşmesi'ne uygun olduğu için büyük ölçüde benzer, ama bazı farklar var. Bu bölüm,
sistemin Türk levhalarına ne kadar genellediğini ölçüyor.

### 7.1 Yöntem

Türkiye'de çekilmiş etiketli bir fotoğraf seti olmadığı için **sentetik bir test seti**
oluşturduk:

1. Wikimedia Commons'tan Türkiye trafik levhalarının çizimleri indirildi (149 çizim).
   GTSRB'nin 43 sınıfından **40'ının** Türkiye karşılığı var. Türkiye setinde hız sınırı
   20, 100 ve 120 levhaları bulunmuyor.
2. Her çizim, GTSDB'nin gerçek yol sahnelerinden kesilmiş levhasız arka planlara
   yerleştirildi. Gerçek kamera koşullarını taklit etmek için rastgele perspektif, ±10°
   döndürme, parlaklık ve renk değişimi, bulanıklık, sensör gürültüsü, düşük çözünürlük
   (26-64 piksel) ve JPEG sıkıştırması uygulandı. Her sınıftan 40, toplam **1 600 test
   görüntüsü** üretildi.
3. İnce ayar deneyi için **farklı arka plan görüntüleri** kullanılarak ayrı bir 1 600
   görüntülük eğitim seti üretildi.

![Sentetik örnekler](../outputs/turkiye_sentetik/onizleme.png)

**Kontrol grubu.** Düşük bir sonucun nedeni "Türk levhası olması" mı, yoksa "fotoğraf değil
çizim olması" mı? Bunu ayırabilmek için sınıfları **sonuçları görmeden önce**, Almanya'daki
karşılıklarıyla görsel olarak karşılaştırıp üç gruba ayırdık:

| Grup | Sınıf sayısı | Örnekler |
|---|---|---|
| Tasarım aynı | 30 | Yol ver, Ana yol, tehlike uyarıları, mecburi yönler |
| Yalnızca yazı tipi farklı | 5 | Hız sınırı 30, 50, 60, 70, 80 |
| Tasarım farklı | 5 | **DUR** (STOP yerine), Hız sınırı 80 sonu, Bütün yasaklama sonu, Geçme yasağı sonu (2) |

"Tasarım aynı" grubundaki başarı, çizim ile fotoğraf arasındaki farkın etkisini
gösterir. Gruplar arasındaki fark ise ülke farkının etkisini gösterir.

### 7.2 Sonuçlar (modeller hiç değiştirilmeden)

| Model | Genel (3 tekrar ort.) | Tasarım aynı | Yalnızca yazı tipi | Tasarım farklı |
|---|---|---|---|---|
| CNN | %89,6 ± 1,0 | %92,2 | %100,0 | %63,8 |
| CNN + CLAHE | %88,0 ± 0,3 | %92,5 | %100,0 | %49,2 |
| **ResNet18** | **%91,1 ± 1,4** | %92,3 | %100,0 | **%74,7** |
| ResNet18 + CLAHE | %88,9 ± 2,0 | %92,0 | %99,8 | %59,5 |

![Sınıf bazında doğruluk](../outputs/turkiye_sentetik/sinif_bazinda.png)

- **Hız sınırlarındaki yazı tipi farkı hiç sorun olmadı.** Beş sınıfın hepsinde %100.
- **"DUR" levhası %100 doğru tanındı.** Model, eğitimde hiç "DUR" yazısı görmemesine
  rağmen levhayı **sekizgen şeklinden ve kırmızı renginden** tanıyor. Bu, CNN'lerin metni
  okumadığını, şekil ve renk örüntülerini öğrendiğini gösteren güzel bir örnek.
- **"Yasak sonu" levhaları en büyük sorun.** "Hız sınırı 80 sonu" yalnızca %22 doğru (3 tekrar
  ortalaması). Tohum 42 modeli bu levhanın 40 görüntüsünden 34'ünü "Hız sınırı 80" sandı. Almanya'da bu levhanın tamamı gri ve soluk, Türkiye'de ise
  beyaz zemin üzerinde net siyah rakamlar ve tek bir kalın şerit var. Model büyük ihtimalle
  "yasak sonu" kavramını *gri renk ve ince çizgiler* olarak öğrenmiş. Net rakamları görünce
  levhayı hız sınırı levhası sanıyor. "Geçme yasağı sonu" levhaları da (%70 ve %81) aynı
  nedenle "Geçmek yasak" sanıldı.
- **Önceden yapılan gruplamanın bir sınırı ortaya çıktı.** "Tasarım aynı" grubundaki
  ortalama %92 iken iki sınıf grubu aşağı çekti: **Bisiklet geçebilir (%1)** ve **Yaya
  geçidi (%42)**. Sonuçları gördükten sonra çizimleri GTSRB örnekleriyle yan yana
  karşılaştırdık (aşağıdaki şekil). Türkiye'deki bisiklet levhasında bisikletin üzerinde
  **bir sürücü** var, yaya geçidi levhasında ise yayanın altında **zebra çizgileri** var.
  Almanya'daki levhalarda bunlar yok. Yani bu iki levha aslında "tasarım farklı" grubuna
  aitti, ama gruplamayı yaparken bu ayrıntıları kaçırmıştık. Grupları sonuçlara bakarak
  değiştirmek bilimsel olarak doğru olmayacağı için tabloyu önceden belirlenen gruplarla
  bıraktık ve bu durumu burada açıkça belirtiyoruz. Bilgi olarak: bu iki sınıf hariç
  tutulduğunda "Tasarım aynı" grubunun başarısı %97,4. Bu değer, çizim ile fotoğraf
  arasındaki farkın etkisinin küçük olduğunu düşündürüyor.
- **ResNet18 farklı tasarımlara en dayanıklı model** (%74,7). CNN'ler (%49-64) ve CLAHE'li
  sürümler daha kötü. ImageNet'te önceden eğitilmiş özellikler, daha önce görülmemiş
  tasarımlara daha iyi genelleşiyor gibi görünüyor. Ancak her grupta yalnızca 5 sınıf var,
  bu yüzden bu karşılaştırmanın istatistiksel gücü sınırlı.

![Türk ve Alman levhaları karşılaştırması](../outputs/turkiye_sentetik/farklar.png)

### 7.3 İnce ayar

ResNet18, sentetik eğitim setiyle 15 epoch ince ayarlandı (öğrenme oranı 1e-4, BatchNorm
dondurulmuş). İnce ayar iki farklı biçimde yapıldı: yalnızca Türk görüntüleriyle, ve her
mini-batch'in yarısı GTSRB'den gelecek şekilde (**replay**, unutmayı önlemek için).

| | Türk sentetik testi | GTSRB testi (Almanya) |
|---|---|---|
| İnce ayar öncesi (ResNet18, tohum 42) | %92,6 | %99,24 |
| İnce ayar, yalnızca Türk verisi | **%100,0** | %98,91 |
| İnce ayar + GTSRB replay | **%100,0** | %98,82 |

- Türk levhalarında başarı %100'e çıktı. Ancak bu sonuç **iyimser bir üst sınır**: Eğitim
  ve test görüntüleri farklı arka planlara sahip olsa da aynı çizimlerden üretildi. Gerçek
  levhalar fiziksel olarak çeşitlilik gösterir (solma, kir, eğilme, farklı üreticiler), bu
  çeşitlilik sentetik veride yok.
- **Unutma etkisi küçük:** GTSRB başarısı yalnızca 0,3-0,4 puan düştü.
- **Replay bu deneyde unutmayı azaltmadı.** İki sonuç arasındaki 0,09 puanlık fark,
  tekrarlar arasındaki normal dalgalanmanın (±0,20) içinde kalıyor. Kısa bir ince ayarda
  unutma zaten az olduğu için replay'in faydası görünmemiş olabilir.

### 7.4 Gerçek fotoğraflarla doğrulama

Sentetik veri, gerçek fotoğrafların yerini tutmaz. Aynı betik, gerçek fotoğraflarla da
çalışacak şekilde hazırlandı ([src/evaluate_turkish.py](../src/evaluate_turkish.py)).
Fotoğraflar sınıf numarasına göre `data/turkiye/<sınıf>/` klasörlerine konup
`--finetune` ile çalıştırıldığında, fotoğrafların yarısıyla ince ayar yapılır ve diğer yarısında
ölçüm yapılır. Bu bölümdeki bulgular (özellikle yasak sonu, bisiklet ve yaya geçidi
levhaları) gerçek fotoğraflarla kontrol edilmeye değer.

**Kaynak ve lisans:** Kullanılan 40 çizimin hepsi Wikimedia Commons'tan alındı ve
CC BY-SA 4.0 lisanslıdır. Yazarlar: Gigillo83 (34 çizim; bunlardan biri Fry1989'un
çiziminden türetilmiş) ve มองโกเลีย๔๔ (5 çizim). Dosya bazında yazar, lisans ve bağlantılar
`data/turkiye_wikimedia/kaynaklar.json` dosyasındadır. Bu çizimlerden üretilen sentetik
görüntüler de aynı lisansla paylaşılmalıdır.

## 8. Gerçek dünya testi: İstanbul sürüş videosu

### 8.1 Gözlenen sorunlar

Sistem, İstanbul'da çekilmiş 9 dakikalık bir sürüş videosunda (1080p, 60 fps, gündüz ve akşam)
denendi. Video üçüncü bir kişiye aittir. Yalnızca değerlendirme için kullanıldı, kareleri bu
raporda paylaşılmadı. Üç sorun görüldü:

1. **Yanlış tespitler:** Otobüs ve minibüslerin yuvarlak arka lambaları "Taşıt giremez", "Dur" ve
   "Hız sınırı" levhası sanıldı. Benzer biçimde araç logoları (FIAT, VW), dükkân tabelaları ve
   servis araçlarının "OKUL TAŞITI" panoları da levha sanıldı. YOLO bunları "yuvarlak, kırmızı
   çerçeveli nesne" olarak buluyor. 43 sınıflı sınıflandırıcının ise "bu bir levha değil" deme
   imkânı yok.
2. **Tanınmayan levhalar:** Türkiye'de sık görülen, ama GTSRB'de karşılığı olmayan levhalar en
   yakın sınıfa atandı. Örnekler: sağdan katılan yol, duraklamak ve park etmek yasak, U dönüşü
   yasak, azami yükseklik. Kareden kareye sınıf da değişiyordu ("Kavşakta ana yol" ↔ "Dikkat").
3. **Adet sayımı:** Uygulama, aynı levhayı göründüğü her karede yeniden sayıyordu. 60 fps bir
   videoda 2 saniye görünen tek bir levha 120 kez sayılıyordu.

### 8.2 Çözümler

**Levha takibi (ByteTrack).** YOLO'nun tespitleri kareler boyunca takip edilerek her fiziksel
levhaya bir iz numarası verildi. İzin sınıfı, bütün karelerdeki sınıf olasılıklarının
tespit güveniyle ağırlıklı toplamıyla (oylama) belirlenir. En az 3 karede görülmeyen izler
sayılmaz. Böylece her levha bir kez sayılıyor ve sınıfın kareden kareye değişmesi bitiyor.

**İki yeni sınıf.** Sınıflandırıcıya "Levha değil" (43) ve "Tanınmayan levha" (44) sınıfları
eklendi. "Levha değil" sonucu çıkan izler gösterilmiyor. Bu sınıfların eğitim verisi:

| Sınıf | Kaynak | Örnek |
|---|---|---|
| Levha değil | GTSDB sahnelerinden levhasız rastgele kesitler | 3 000 |
| | YOLO'nun GTSDB eğitim görüntülerindeki yanlış tespitleri | 79 |
| | **Videonun ilk yarısında** elle etiketlenmiş 31 yanlış tespit izi | 140 kesit |
| Tanınmayan levha | GTSRB'de karşılığı olmayan 98 Türk levhası çiziminden sentetik görüntü | 2 940 |
| | Videonun ilk yarısında etiketlenmiş 16 tanınmayan levha izi | 178 kesit |
| Bilinen sınıflar (ek) | Bilinen 40 sınıfın Türk çizimlerinden sentetik görüntü (Bölüm 7.3'teki eğitim seti) | 1 600 |

**Sert negatif madenciliği (hard negative mining).** Videonun ilk yarısında (0:00-4:30) YOLO ve
ByteTrack ile 94 levha adayı izi toplandı. Her iz, kesitlerine bakılarak elle etiketlendi:
levha, levha değil, tanınmayan levha ya da belirsiz.

**Uygulamada geri bildirim.** Kullanıcı bir levhayı "yanlış tespit" olarak işaretlediğinde kesitleri
`data/yanlis_tespitler/` klasörüne kaydediliyor. Bir sonraki eğitimde bunlar da "Levha değil"
örneği olarak kullanılıyor.

### 8.3 Değerlendirme protokolü

Videonun **ikinci yarısı (4:30-9:00) eğitimde hiç kullanılmadı**. Bu bölümde toplanan 132 iz
yalnızca kesit görüntülerine bakılarak, model tahminleri görülmeden etiketlendi: 25 yanlış tespit,
36 tanınmayan levha, 46 bilinen levha ve 25 belirsiz. Belirsizler değerlendirmeye alınmadı.
Bütün modeller **aynı tespit kesitlerini** sınıflandırdı, yani karşılaştırılan tek şey
sınıflandırıcı. Videonun ilk yarısındaki 29 bilinen levha izi de eğitimde kullanılmadığı için
doğrulama seti olarak kullanıldı.

**Şeffaflık notu.** Reddetme sınıflı modelin ilk sürümü (v1) test yarısında bilinen levhaların
bir kısmını "tanınmayan" olarak işaretledi. Hata incelendiğinde nedeni bulundu: "Tanınmayan levha"
örneklerinin hepsi Türk çizimlerinden, bilinen sınıfların örneklerinin hepsi ise Alman
fotoğraflarından geliyordu. Model bu yüzden "Türk tasarımı = tanınmayan" kısayolunu öğrenmişti.
Sorun test sonucuna bakarak fark edildiği için düzeltmenin (Türk tasarımlı bilinen sınıf
örneklerinin eklenmesi, v2) işe yarayıp yaramadığına **doğrulama setinde** karar verildi. Test
yarısı v2 için yalnızca bir kez ölçüldü. İki sürümün sonuçları da aşağıda verilmiştir.

### 8.4 Sonuçlar

**GTSRB test seti (12 630 görüntü):**

| Model | Doğruluk | Gerçek levhayı "levha değil" sanma | "Levha değil" doğrulama örneklerini reddetme | "Tanınmayan" doğrulama örneklerini ayırma |
|---|---|---|---|---|
| ResNet18 (43 sınıf) | %99,24 | - | - | - |
| ResNet18 + red v1 | %99,20 | %0,23 | %99,8 | %93,8 |
| **ResNet18 + red v2** | **%99,39** | **%0,18** | %99,8 | %90,1 |
| CNN+CLAHE + red v2 | %97,48 | %1,36 | %100 | %93,5 |

**Doğrulama: videonun ilk yarısındaki bilinen levhalar (29 iz):**

| Model | Doğru sınıf |
|---|---|
| ResNet18 (43 sınıf) | 28 / 29 |
| ResNet18 + red v1 | 18 / 29 |
| **ResNet18 + red v2** | **25 / 29** |

**Test: videonun ikinci yarısı (eğitimde ve model seçiminde kullanılmadı):**

| Model | Ekranda gösterilen yanlış tespit | Bilinen levha doğru | Tanınmayan levha doğru | Tanınmayan levhaya bilinen sınıf adı verme |
|---|---|---|---|---|
| ResNet18 (43 sınıf) | 17 / 25 | 35 / 38 | 0 / 30 | 30 / 30 |
| ResNet18 + red v1 | 3 / 25 | 29 / 38 | 19 / 30 | 0 / 30 |
| **ResNet18 + red v2** | **4 / 25** | **37 / 38** | **20 / 30** | **5 / 30** |
| CNN+CLAHE (43 sınıf) | 17 / 25 | 33 / 38 | 0 / 30 | 30 / 30 |
| CNN+CLAHE + red v2 | 7 / 25 | 33 / 38 | 25 / 30 | 2 / 30 |

- **ResNet18 + red v2, ekranda gösterilen yanlış tespitleri 17'den 4'e indirdi (%76 azalma).**
  Üstelik bilinen levhalarda eski modelden daha iyi sonuç verdi (35 → 37 / 38). Hâlâ
  gösterilen 4 yanlış tespit şunlar: bir araç logosu, bir dükkân tabelası, bir marka logosu ve bir
  lamba. Eğitim yarısında bu türlerden yalnızca birkaç örnek vardı.
- Tanınmayan levhaların 20'si doğru ayrıldı, 5'i reddedildi. 5'ine ise hâlâ bilinen bir sınıfın
  adı verildi. Eski modelde bu sayı 30'du.
- Küçük CNN'in 45 sınıfı öğrenmesi GTSRB doğruluğunu düşürdü (%99,1 → %97,5). Bu yüzden
  uygulamada önerilen model ResNet18 + red v2 oldu.
- **Sınırlılık:** Değerlendirme tek bir video ve tek bir etiketleyiciyle yapıldı. 25 yanlış tespit
  ve 38 bilinen levha küçük örneklemlerdir. Sonuçlar eğilim olarak yorumlanmalı, kesin oran
  olarak değil.

### 8.5 Türkiye'ye özgü levha sınıfları

"Tanınmayan levha" sınıfı, levhanın varlığını doğru bildiriyor ama adını vermiyor. Bu yüzden
İstanbul videosunda sık görülen 15 Türk levhası yeni sınıf olarak eklendi:

| Kaynak | Sınıflar |
|---|---|
| Roboflow "Trafik işaretleri veriseti" (Gökhan E, CC BY 4.0, 5 297 gerçek Türkiye yol fotoğrafı) | Park etmek yasaktır, Sağa/Sola dönülmez, Durak, Park yeri. Ayrıca mevcut sınıflardan Dur, Girişi olmayan yol, Hız sınırı 20/30 ve mecburi yönler. Trafik lambaları "Levha değil" örneği olarak kullanıldı. |
| Wikimedia çizimleri (sentetik) | Duraklamak ve park etmek yasaktır, U dönüşü yasaktır, Yayalar giremez, Azami yükseklik, Hız sınırı 40/90, Sağdan/Soldan katılan yol, Sağdan/Soldan tali yol kavşağı |
| İstanbul videosunun ilk yarısı | Alt etiketlenmiş 13 iz (sağdan katılan yol, sağdan tali yol, azami yükseklik vb.) |

Roboflow'daki 15 937 görüntülük "Turkey Road Sign" seti aynı 16 sınıfa sahip. Görüntü sayısı
yaklaşık 3 kat fazla, bu da Roboflow'un veri artırmasıyla şişirilmiş bir kopya olduğunu
düşündürüyor. Orijinal fotoğrafları kullanmak için 5 297 görüntülük sürüm seçildi. Etiketli
Türk levhası fotoğrafları içeren, üyelik gerektirmeden indirilebilen bir veri seti bulunamadı.

60 sınıflı model (ResNet18, 43 GTSRB + 2 reddetme + 15 Türkiye sınıfı) sonuçları:

| Ölçüm | 45 sınıflı model | 60 sınıflı model |
|---|---|---|
| GTSRB test doğruluğu | %99,39 | %99,29 |
| Roboflow test bölümü (725 gerçek Türk levhası) | - | %99,17* |
| Video testi: bilinen levha doğru | 37 / 38 | 37 / 38 |
| Video testi: gösterilen yanlış tespit | 4 / 25 | 5 / 25 |
| Video testi: Türk levhasına **doğru ad** | 0 / 30 | **9 / 30** |
| Video testi: gerçek Türk levhasını "levha değil" diye **gizleme** | 5 / 30 | **9 / 30** |

\* Roboflow setinin bölümleri aynı sürüşlerden alınmış ardışık kareler içerebileceği için bu sonuç
iyimser olabilir.

- **Sağa ve sola dönülmez** levhalarının sekizi de artık adıyla doğru tanınıyor. Bunlar
  daha önce "Hız sınırı 70" ya da "Tanınmayan" olarak işaretleniyordu.
- **"Park etmek yasaktır" levhasının İstanbul'daki farklı tasarımları** (içi çizili "P"
  harfli ve yazılı panolu olanlar) "Levha değil" sayılıp gizlendi. Eğitim verisindeki park yasak
  levhalarının hepsi sade tasarımdaydı. Model daha önce görmediği bir tasarımı levha olarak
  kabul etmedi. Bu en istenmeyen hata türüdür: bir levhayı yanlış adlandırmak, onu hiç
  göstermemekten iyidir.
- **"Duraklamak ve park etmek yasaktır"** (X'li) levhalarının çoğu "Park etmek yasaktır" sanıldı.
  X'li levhanın yalnızca çizim örnekleri vardı, sade levhanın ise yüzlerce gerçek fotoğrafı.
  Hata aynı levha ailesi içinde kaldı.
- Bu sorunlar test yarısında görüldü. Bu iki tasarımın doğrulama yarısında örneği bulunmadığı
  için, test setine bakarak modeli değiştirmek yerine sonuçlar olduğu gibi raporlandı.
  Uygulamada varsayılan model temkinli olan 45 sınıflı model olarak bırakıldı. 60 sınıflı model
  "deneysel" seçenek olarak sunuluyor.
- *Sonraki gelişme:* Bu 60 sınıflı model, Bölüm 8.6'da 159 sınıflı modelle ve "emin değilsen
  gizleme" kuralıyla değiştirildi. Gizlenen gerçek Türk levhası sayısı 9'dan 0'a indi ve
  uygulamanın varsayılanı 159 sınıflı model oldu.

**Sonuç ve yol haritası.** Yeni bir levha türünü öğretmenin en etkili yolu, o türün gerçek
fotoğraflarını eklemektir. Uygulamaya bunun için **"Levhayı etiketle…"** özelliği eklendi:
Kullanıcı bir levhaya sağ tıklayıp doğru adı seçtiğinde kesitler `data/etiketli_kesitler/`
klasörüne kaydediliyor ve bir sonraki eğitimde kullanılıyor. Böylece model, kullanıldıkça
Türkiye'deki levha çeşitliliğini öğrenebilir. Buna "aktif öğrenme" denir.

### 8.6 Türk sahneleriyle tespit ve tüm Türk levha seti

İkinci bir İstanbul videosunda (yağmurlu, 12 dakika) iki sorun daha görüldü. Mavi kare
**"Okul geçidi" bilgi levhaları** hiç gösterilmedi ve "bozuk satıhlı yol" gibi uyarı levhaları
"Tanınmayan" kaldı. İnceleme sorunun iki katmanda olduğunu gösterdi:

1. **Tespit:** GTSDB'de kare biçimli mavi bilgi levhası yok. YOLO bu levhaları ya hiç bulmuyor
   ya da %4-30 güvenle buluyordu. Roboflow'un gerçek Türk sahnelerinden oluşan test bölümünde
   eski modelin **recall'u yalnızca 0,10** çıktı (mAP@0.5 = 0,13).
2. **Sınıflandırma:** Türkiye'de 150'den fazla resmi levha var, model ise yalnızca 60 sınıf
   biliyordu.

**Tespit modeli yeniden eğitildi** (YOLOv8s, mevcut modelden başlayarak). Kullanılan veri:
GTSDB, Roboflow'un gerçek Türk sahneleri (trafik lambası kutuları çıkarılarak) ve GTSDB
fotoğraflarına 171 farklı Türk levhası çiziminin rastgele boyut, açı ve ışıkla yapıştırıldığı
1 200 sentetik sahne. Eğitim 40 epoch olarak planlandı. Doğrulama mAP'i 14. epoch'tan sonra
0,96-0,97 bandında sabitlendiği için 20. epoch'ta durduruldu.

| Test seti | Eski YOLO | Yeni YOLO (Türk sahneli) |
|---|---|---|
| GTSDB (Almanya, 300 görüntü) | mAP 0,986 · recall 0,977 | mAP **0,989** · recall 0,978 |
| Roboflow (Türkiye, 528 görüntü) | mAP 0,130 · recall **0,10** | mAP **0,969** · recall **0,93** |

Roboflow test bölümü eğitimdekilere benzeyen kareler içerebileceğinden ikinci satır iyimser
olabilir. Ama iyileşmenin büyüklüğü bu belirsizliği fazlasıyla aşıyor.

**Sınıflandırıcıya tüm Türk levha seti eklendi:** 114 Türk sınıfı, toplam 159 sınıf. Adlar
Karayolları levha listesine göre, Wikimedia çizimlerine bakılarak verildi. Wikimedia
açıklamaları resmi adları içermediği için bazı adlar yaklaşık olabilir. Aynı anlamdaki varyantlar
tek sınıfta toplandı. Örneğin tehlikeli madde taşıyan araçların yönünü gösteren üç levha tek sınıf.

**İki karar kuralı eklendi:**
- **"Emin değilsen gizleme":** Bir iz yalnızca oyların yarıdan fazlası "Levha değil" ise
  gizleniyor. Aksi halde "Tanınmayan levha" olarak gösteriliyor. Bu kural "bozuk satıhlı yol"
  levhasının gizlenmesini önledi.
- **Kopan izleri birleştirme:** Takip bir levhayı kısa süre kaybedip yeni numara verirse, aynı
  sınıftaki ve 1 saniye içinde aynı yerde başlayan iz eski izle birleştiriliyor. Aynı levhanın
  iki kez sayılması böylece önlendi.

**İstanbul videosunun test yarısı (aynı tespit kesitleri, yalnızca sınıflandırıcı farkı):**

| Model | Gösterilen yanlış tespit | Bilinen levha doğru | Türk levhasına doğru ad | Gizlenen gerçek Türk levhası |
|---|---|---|---|---|
| ResNet18 (43 sınıf) | 17 / 25 | 35 / 38 | 0 / 30 | 0 / 30 |
| ResNet18 + red (45 sınıf, v2) | 6 / 25 | 37 / 38 | 0 / 30 | 0 / 30 |
| **ResNet18 + Türk seti (159 sınıf)** | 6 / 25 | **37 / 38** | **10 / 30** | **0 / 30** |

Doğrulama yarısındaki bilinen levhalarda da (29 iz) sıra aynı: 159 sınıflı model 27/29,
45 sınıflı model 25/29. Uygulamanın varsayılanı 159 sınıflı model oldu.

**Şeffaflık notları:**
- "Tanınmayan" örneklerine 253 Türk çizimi eklenerek eğitilen bir 45 sınıflı sürüm (v3) test
  yarısında bilinen levhalarda geriledi (37 → 28 / 38). "Türk tasarımı = tanınmayan" kısayolu
  yeniden ortaya çıktı. Bu sürüm kullanılmadı, önceki sürüm (v2) geri yüklendi.
- Test yarısı bu bölümde birden fazla kez ölçüldü. Model seçimi doğrulama yarısında da
  doğrulandı, ama sonuçlar yine de bu kullanım göz önünde tutularak yorumlanmalı.
- 159 sınıflı modelde kalan hataların çoğu **"Duraklamak ve park etmek yasaktır"** levhasının
  **"Park etmek yasaktır"** sanılması (9 iz). İkisi aynı levha ailesinde. Birincisinin yalnızca
  çizim örnekleri, ikincisinin ise gerçek fotoğrafları var.

**Yağmurlu videoda:** Eski sistemin hiç göstermediği iki mavi "Okul geçidi" levhası doğru
adlarıyla gösterildi. "U dönüşü yasaktır" ve "Girişi olmayan yol" levhaları adlandırıldı.
"Bozuk satıhlı yol" levhası ise gizlenmek yerine "Tanınmayan levha" olarak gösterildi. Model
bu levhanın yalnızca çizimlerini gördüğü için ad verecek kadar emin olamadı.

### 8.7 Açık küme tanıma: denenen ve işe yaramayan bir yöntem

Üçüncü bir İstanbul videosunda (Ataşehir) Ataşehir Belediyesi'nin yuvarlak çiçek logosu
**"Hız sınırı 50" (%92 güvenle)** olarak işaretlendi. Bu, makine öğrenmesinde **açık küme tanıma**
(open-set recognition) denen bilinen bir sorun. Sınıflandırıcı, eğitimde hiç görmediği bir
nesneyi de bildiği sınıflardan birine benzetmek zorunda.

**Denenen yöntem: prototip benzerliği.** Her sınıf için, eğitim örneklerinin öznitelik
vektörlerinin (son katman öncesi, 512 boyut, L2 normlu) ortalaması alınarak bir "prototip"
hesaplandı. Yeni bir tespitin, tahmin edilen sınıfın prototipine kosinüs benzerliği düşükse
"Tanınmayan", hiçbir levha prototipine benzemiyorsa "Levha değil" sayılacaktı. Eşikler
doğrulama verisinde, doğru tanınan levhaların %99'unu geçirecek şekilde seçildi.

**Sonuç: işe yaramadı.** Ölçümler (`src/build_prototypes.py`):

| | "Hız sınırı 50" prototipine benzerlik |
|---|---|
| Ataşehir logosu (5 kare) | 0,84 - 0,94 |
| Gerçek levhalar, İstanbul doğrulama yarısı (365 kesit), medyan | 0,96 |
| Gerçek levhalar, en düşük %10 | < 0,81 |

Logo, modelin öznitelik uzayında yağmurlu, uzak ya da bulanık birçok gerçek levhadan **daha
yakın** duruyor. Logoyu yakalayacak bir eşik, gerçek levhaların yaklaşık üçte birini de
"tanınmayan" sayardı. GTSRB doğrulama verisinde seçilen eşikler (medyan 0,987) gerçek video
koşullarında hiç kullanılabilir değildi. Bu da veri dağılımı kaymasının (domain shift) bir başka
örneği. Yöntem uygulamada **kapalı** bırakıldı (`similarity=False`), kodu ve ölçümleri ise korundu.

**Çıkarılan ders:** Logolar gibi levhaya benzeyen nesneleri modele ancak örnek göstererek
öğretmek mümkün. Bu yüzden uygulamaya **"Geri bildirimlerle modeli yeniden eğit"** düğmesi
eklendi. Kullanıcının "Yanlış tespit" ve "Levhayı etiketle…" ile topladığı kesitler, tek tıkla
yeniden eğitimde kullanılıyor (~15-20 dk). Mevcut model önce yedekleniyor, eğitim başarısız
olursa geri yükleniyor. Bu, bir **aktif öğrenme** döngüsü: Model kullanıldıkça, kullanıldığı
şehrin logolarını ve levha varyantlarını öğreniyor.

### 8.8 Klasik görüntü işlemeyle doğrulama: kırmızı çerçeve kontrolü

Literatürde levha tespitindeki yanlış pozitifler için önerilen yöntemlerden biri, adayın
**renk ve geometri** bakımından gerçekten bir levha gibi görünüp görünmediğini kontrol etmek.
Örneğin kırmızı piksellerin çerçeve boyunca simetrik dağılıp dağılmadığına bakılabilir. Bu fikir
şöyle uygulandı (`src/color_check.py`):

1. Sınıflandırıcı **kırmızı çerçeveli bir sınıf** tahmin ettiğinde (hız sınırları, yasaklar,
   uyarı üçgenleri, yol ver) kontrol devreye giriyor. Mavi levhalar, düz kırmızı zeminli DUR ve
   Girişi olmayan yol, sarı Ana yol levhası kontrolden geçmiyor.
2. Kesit 64×64'e getirilip **HSV** uzayına çevriliyor. Kırmızı, ton ekseninin iki ucunda
   (0-12 ve 155-180) yer alıyor.
3. Levhanın biçimine göre bir **bant maskesi** oluşturuluyor: dairelerde dış halka, uyarı
   üçgenlerinde kenar bandı, yol ver levhasında ters üçgen bandı. Bant **16 açısal dilime**
   bölünüp kırmızı içeren dilimlerin oranı ("kapsama") hesaplanıyor. Bu ölçü, levhanın bir kısmı
   bir direk ya da ağaç tarafından kapansa bile sağlam kalıyor.
4. Kapsama **sıfırsa**, yani çerçevede hiç kırmızı yoksa, o kare "Levha değil" oyu veriyor.
   Oylama kuralı gereği bir iz ancak karelerinin yarıdan fazlası bu oyu verirse gizleniyor.
   Görüntü kenarına değen (kesik) levhalar kontrol edilmiyor. Tek fotoğrafta oylama olmadığı
   için levha gizlenmiyor, "Tanınmayan" olarak gösteriliyor.

**Eşik ve kırmızı tanımı doğrulama verisiyle seçildi** (İstanbul videosunun ilk yarısındaki
48 gerçek kırmızı çerçeveli iz ve Ataşehir logosu):

| Kırmızı tanımı | Kırmızı bulunamayan gerçek levha karesi | Gizlenecek gerçek iz | Ataşehir logosu |
|---|---|---|---|
| Katı HSV (S ≥ 55) | %11,4 | — | kapsama 0 |
| **Gevşek HSV (S ≥ 30)** | **%3,4** | **1 / 48** (kenarda kesik levha, kural gereği muaf) | **kapsama 0** |
| LAB a\* (göreli) | %29,7 | — | kapsama 0 |

Alacakaranlıkta ve ters ışıkta kırmızı çerçeve pembe ya da soluk göründüğü için katı eşikler
gerçek levhaları kaçırıyordu.

**Sonuçlar:**
- **Ataşehir:** Logo artık gösterilmiyor. Aynı sahnedeki altı gerçek levhanın hepsi korundu.
- **İstanbul test yarısı:** Gösterilen yanlış tespit 6 → 5. Bilinen levhalarda doğru sayısı
  37/38'de kaldı, gizlenen gerçek levha 0.
- **Yağmurlu video:** Sonuçlar değişmedi.

**Sınırlılık:** Kontrol yalnızca kırmızı çerçeveli sınıflarda işe yarıyor. Test yarısında kalan
yanlış tespitlerin üçü kapsam dışında: FIAT logosu "Dur" sanılıyor (kırmızı zemin üzerinde beyaz
yazı), Vodafone logosu ise "Ana yol" sanılıyor (sarı). Bunlar için benzer şekil ve renk kontrolleri
(sekizgen biçim, elmas biçimli sarı alan) eklenebilir. Ama renkleri levhanınkiyle aynı olduğu için
asıl çözüm yine örnek göstererek öğretmek.

Bu bölüm, projenin genel bir bulgusunu da özetliyor: **Derin öğrenme ile klasik görüntü işleme
birbirinin rakibi değil, tamamlayıcısıdır.** Sınıflandırıcının logoyu "Hız sınırı 50" sanma
hatası, bir HSV renk maskesiyle çözüldü.

### 8.9 Masaüstü uygulaması

Bütün sistem, çift tıklayınca açılan bir masaüstü uygulamasına (`YolIsaretiTanima.exe`)
dönüştürüldü:

- **Başlatıcı:** Paketleri kontrol eder, eksik varsa kurar (NVIDIA GPU varsa CUDA sürümünü).
- **Tarama:** Fotoğraf, klasör, video ve kamera.
- **Video oynatıcı:** Duraklat/devam, ±5 sn, zaman çubuğuyla atlama, "her N. kare" hız seçeneği.
- **Levha galerisi:** Her levhanın en net ekran görüntüsü. Tıklayınca videoda o ana gidilir. Sağ
  tıkla "Levhayı etiketle…" ve "yanlış tespit" geri bildirimi verilir.
- **Doğru sayım:** Video geri sarılıp aynı bölüm tekrar oynatıldığında, aynı karede aynı konumda
  görülen levha daha önce sayılmış levhayla birleştirilir ve yeniden sayılmaz.
- **Performans:** Bir 1080p karenin işlenmesi ölçüldü: tespit 16 ms, sınıflandırma 6 ms, çizim
  1 ms. Video dosyasına yazma ayrı iş parçacığında yapılıyor. Uygulama ~34 kare/sn işleyebiliyor
  ve videoları gerçek hızında oynatıyor. İlk sürümde etiketlerin tüm kareyi PIL'e çevirerek
  çizilmesi ve dosyaya yazmanın aynı iş parçacığında yapılması hızı ~17 kare/sn'de tutuyordu.
- **Hız (ikinci iyileştirme):** Yeni bir 1080p 60 fps test videosunda adımlar tek tek ölçüldü:
  video çözme 13 ms (video AV1 formatındaydı ve işlemcide çözülüyordu), tespit 16 ms,
  sınıflandırma 6 ms, takip/çizim/ekran 5 ms. Çözme ile GPU işlemi sırayla yapıldığı için GPU
  boşta bekliyordu. Üç değişiklik yapıldı:
  - Kareler ayrı bir iş parçacığında önceden okunuyor. İleri/geri atlama için okunan kareler
    "nesil" numarası taşıyor ve atlamadan önce okunmuş kareler atılıyor.
  - Video mümkünse ekran kartında çözülüyor (kare başına 6,6 → 4,0 ms). Donanım ile yazılım
    çözme arasındaki piksel farkı ortalama 1 gri seviyesinin altında.
  - 50 fps üstü videolarda otomatik olarak "Her 2. kare" seçiliyor.

  Uygulamada, gerçek hız kapalı ve her 2. kare ayarında işleme hızı yaklaşık %55 arttı. Gerçek
  hızda oynatmada 25 yerine **30 kare/sn** işleniyor, yani 60 fps video artık kendi hızında
  oynuyor. "Her kare" modunda 48 kare/sn işleniyor. Buradaki darboğaz artık tespit modelinin
  kendisi. TensorRT bunu düşürebilir, ama exe'nin paket kurulumunu ağırlaştıracağı için
  kullanılmadı.
- **Kararlılık:** Arayüz ile işleme iş parçacığının aynı levha listesine eşzamanlı erişmesi seyrek
  bir donmaya yol açıyordu. Sayım işleme iş parçacığına taşındı ve arayüz döngüsü hatalara karşı
  korumalı hale getirildi.
- **Kayıt:** Bütün taramalar SQLite veritabanına yazılıyor. Her levha için ekran görüntüsü,
  ilk/son görülme anı ve güven değeri saklanıyor. Excel uyumlu CSV dışa aktarımı var.

### 8.10 ETÜ veri seti ve "Tanınmayan" levhaların gizlenmesi

**Sorun.** Ekranda "Tanınmayan levha" olarak görünen nesnelerin bir kısmı gerçekten bilinmeyen
Türk levhalarıydı, bir kısmı da logo ve reklam gibi gürültüydü. Logolar sonsuz çeşitte olduğu
için veri ekleyerek tamamen ortadan kaldırılamaz.

**Uygulamadaki çözüm.** "Tanınmayan levhaları da göster" seçeneği eklendi ve varsayılanı kapalı
yapıldı. Kapalıyken yalnızca adı bilinen levhalar gösterilir, sayılır ve kaydedilir.

**Veri.** Bilinmeyen gerçek levhaları azaltmak için ETÜ Trafik Levhaları Veri Kümesi (Roboflow,
CC BY 4.0) eklendi. Bu set Türkiye'de araç kamerasıyla çekilmiş 1.211 kareden ve 33 sınıftan
oluşuyor.
- Etiketlerin çoğu kutu değil çokgen olarak kaydedilmişti. Çokgenlerin dış kutusu kullanıldı.
- Her sınıfın örnek kesitlerine bakılarak bizim sınıflarımızla eşlendi.
- İki sınıf kullanılmadı. "Sola dönülmez" etiketli kesitlerde ok sağa dönüyordu. "Onarım
  yaklaşım" kesitleri ise tutarsızdı.
- Dört yeni sınıf eklendi (toplam 163): hemzemin geçide yaklaşım (T-28/29), viraj yön levhası
  (T-33), refüj başı (T-34) ve dönüş adası (T-35). Bunlar "Yönlendirme" kategorisinde ve kırmızı
  çerçeve kontrolü bu kategoriye uygulanmıyor.

**Sonuçlar (ResNet18, tek eğitim).**

| Ölçüt | Önceki (159 sınıf) | ETÜ eklenmiş (163 sınıf) |
|---|---|---|
| GTSRB testi | %99,24 | %99,59 |
| Roboflow Türkiye testi | %99,45 | %99,31 |
| ETÜ testi (322 kesit) | - | %98,4 |
| İstanbul test yarısı: bilinen levha doğru | 37/38 | 37/38 |
| İstanbul test yarısı: Türk levhası doğru adla | 10/30 | **19/30** |
| İstanbul test yarısı: P-2 (duraklamak ve park etmek yasak) | 0/10 | **10/10** |
| İstanbul test yarısı: yanlış tespit gösterilen (tümü) | 5/25 | 11/25 |
| … bunlardan bilinen bir levha adıyla gösterilen | 3 | 4 |

ETÜ'nün eğitim ve test bölümleri aynı videolardan rastgele ayrıldığı için ETÜ testi iyimser bir
ölçümdür. İstanbul videosu bağımsız bir testtir. Burada yanlış tespitlerin artışının çoğu
"Tanınmayan" olarak gösteriliyor. Bunlar seçenek kapalıyken görünmez. Görünür kalan yanlış
tespit 3'ten 4'e çıktı, buna karşılık adıyla tanınan Türk levhası sayısı neredeyse iki katına çıktı.

**Tespit modeli.** Önceki tespit modeli ETÜ görüntülerindeki levhaların yalnızca %42'sini
buluyordu. Yeni panoların (refüj başı, dönüş adası, hemzemin geçit) hiçbirini bulamıyordu. Tespit
modeli, ETÜ eğitim görüntüleri eklenerek önceki modelden başlayıp 20 epoch yeniden eğitildi
(yaklaşık 56 dakika).

| Test seti | Önceki tespit modeli | ETÜ ile eğitilen |
|---|---|---|
| GTSDB (Almanya), mAP@0.5 | 0,989 | 0,988 |
| Roboflow Türkiye, recall / mAP@0.5 | 0,930 / 0,969 | **0,957 / 0,975** |
| ETÜ testi, recall / mAP@0.5 | 0,397 / 0,427 | **0,794 / 0,763** |
| ETÜ testi, sınıf bazında bulunan (güven ≥ 0,25) | %42 | **%87** |

ETÜ testinde refüj başı ve dönüş adası 0/20'den 14/20'ye, mavi yaya geçidi levhası 0/26'dan
24/26'ya, kasis levhası 4/21'den 20/21'e çıktı.

**Uçtan uca video testi.** Altı video bölümünde (İstanbul yoğun trafik, yağmurlu İstanbul,
Ataşehir, Ankara) iki tespit modeli aynı sınıflandırıcı ve takiple çalıştırıldı. Gösterilen
her levhanın kesitine tek tek bakıldı:
- Eski modelin levha sandığı 3 araç fren/stop lambası yeni modelde elendi.
- Yeni model 4 gerçek levhayı daha buldu: refüj başı, okul geçidi, ikinci bir girişi olmayan yol
  ve bir mavi yaya geçidi.
- Kayıp olarak yağmurlu videodaki mavi okul geçidi levhası bulunamadı. Ankara'da da bir minare
  tepesi "kontrollü demiryolu geçidi" sanıldı.
- Gösterilen yanlış tespit 4'ten 2'ye indi. Uygulamanın varsayılanı yeni tespit modeli oldu.

### 8.11 Trafik ışıkları

**Yaklaşım.** Ayrı bir model eklemek yerine mevcut iki aşamalı yapı kullanıldı:
- Tespit modeli ışıkları da levhalarla aynı "nesne" sınıfında bulur.
- Sınıflandırıcıya üç sınıf eklendi: kırmızı, sarı ve yeşil ışık (toplam 166 sınıf).
- Veri, Roboflow "Trafik işaretleri veriseti"ndeki ışık kutularından geliyor. Bu kutular daha
  önce bilerek "arka plan" sayılıyordu.

Videoda bir ışık kırmızıdan yeşile döner. Levhalar için kullanılan iz oylaması burada yanlış
olur, bu yüzden ışıklarda kutunun üzerinde o karedeki renk gösterilir. Listede ve galeride ışık,
rengi değişse de tek kalem ("Trafik ışığı") olarak sayılır.

**Sarı ışık sorunu.** Veride yalnızca 13 sarı ışık vardı ve hepsi aynı yerde çekilmişti.
- İlk denemede kırmızı ışık kesitlerinin rengi sarıya kaydırıldı.
- Ekip arkadaşımızın uyarısıyla bir hata fark edildi. Gerçek ışıkta sarı lamba **ortada**
  yanar, bu örneklerde ise üstte yanıyordu. Model "üstte yanan turuncu lamba sarıdır" gibi bir
  kural öğrenebilir ve soluk görünen gerçek bir kırmızı ışığı sarı sanabilirdi.
- Düzeltilmiş yöntemde dikey kasalı kesit üçe bölündü. Yanan üst lamba sarıya boyanıp ortaya
  taşındı, üst ve alt bölmelere kasanın sönük alt lambası kondu.
- Bu işleme uygun kesitler seçildi: yalnızca üst lambası belirgin biçimde yanan dikey kasalar
  (99 kesit).

**Sonuçlar.**
- Sınıflandırıcı, Roboflow'un test ve doğrulama setlerindeki 248 gerçek ışık kesitinde
  %97,7–98,8 doğruluğa ulaştı.
- 159 kırmızı ışığın **hiçbiri sarı sanılmadı**. Tek tehlikeli hata, bir kırmızının yeşil
  sanılmasıydı. Diğer hatalar ışığın "levha değil" denip gösterilmemesiydi.
- Test setinde hiç sarı ışık yok, doğrulamada ise tek bir tane var (doğru tanındı). Bu yüzden
  **sarı ışık başarısı güvenilir biçimde ölçülemedi.** Bu, çalışmanın açık bir sınırlılığıdır.
- Tespit modeli Roboflow testinde ışıkların %1'i yerine **%85'ini** buluyor. Levhalarda değişiklik
  yok (%97,4 → %97,1).
- Dört sürüş videosu 2 saniyede bir kare alınarak tarandı ve 16 ışık tespiti incelendi:
  - 7 gerçek ışık doğru renkle bulundu.
  - **Araç stop lambası hiç ışık sanılmadı.**
  - Yanlış tespitler: bir video sonundaki yeşil "THANKS FOR WATCHING" yazısı, bir uyarı
    levhasının kırmızı kenarı ve kırmızı çiçekler.
- Levha tarafında İstanbul test yarısında Türk levhası tanıma 19/30'dan 21/30'a çıktı.
  Buna karşılık bir "G10" logosu "Hız sınırı 50", yeşil halkalı bir logo da "Yeşil ışık" sanıldı.
  Bilinen bir adla gösterilen yanlış tespit 4'ten 6'ya çıktı.

**Uzaktaki ışıklar.** Kullanıcı testinde yeni bir İstanbul videosunda, direğe asılı ve çok belirgin
yeşil ışıkların tanınmadığı görüldü. İnceleme sonucu:
- Sınıflandırıcı bu ışıkları %90 güvenle doğru tanıyordu.
- Tespit modeli ise yalnızca %9–24 güven veriyordu, yani ışıklar sınıflandırıcıya hiç ulaşmıyordu.
  Bu ışıklar 1080p karede yaklaşık 15×45 pikseldi. Eğitimdeki ışıklar ise çoğunlukla yakından
  çekilmişti.

İki neden bulundu ve düzeltildi:
1. **Etiketsiz ışıklar.** GTSDB ve ETÜ yalnızca levhaları etiketlemiş, sahnelerdeki trafik
   ışıkları etiketsiz. Model bunları "arka plan" diye öğreniyordu.
   - `src/pseudo_label_lights.py` bu ışıkları otomatik etiketledi: düşük eşikli tespit, ardından
     sınıflandırıcıda en az %85 "ışık" ve dikey kutu şartı.
   - 101 ışık bulundu. Gözle kontrolde yaklaşık %90'ı gerçek ışıktı.
2. **Küçük ışık örneği eksikliği.** Gerçek ışık kesitleri 14–70 piksele küçültülüp sahnelerin üst
   yarısına, direğe asılmış gibi 1–3'lü gruplar halinde yapıştırıldı (1.000 eğitim sahnesi).

Sonuçlar:

| Ölçüt | Önceki tespit modeli | Yeni |
|---|---|---|
| Roboflow testi, bulunan ışık | %85 | **%92** |
| Küçük ışık testi (ayrı sentetik sahneler) | - | recall 0,93 |
| Kullanıcı videosu ilk 10 dk, ışık tespiti (saniyede 1 kare) | 12 | **61** (yaklaşık 56'sı gerçek) |
| Roboflow testi, bulunan levha | %97,1 | %96,8 |
| GTSDB testi (aynı etiketlerle), mAP@0.5 | 0,958 | 0,956 |

Yanlış ışık tespitleri çoğunlukla kırmızı veya pembe çiçekler.

### 8.12 Yanlış "Dur" tespitleri

**Sorun.** Kırmızı yuvarlak logolar, Türk bayrakları, kırmızı daire içinde "H" levhaları ve kırmızı
lekeler sıkça "Dur" olarak gösteriliyordu. Kullanıcı videosunun ilk 10 dakikasında 36 iz "Dur" oyu
aldı, bunlardan yalnızca 2'si gerçek DUR levhasıydı. DUR, kırmızı çerçeve kontrolüne (Bölüm 8.8)
uymaz, çünkü çerçevesi değil içi kırmızıdır.

**Denenen ve vazgeçilen yöntem: yazı kontrolü.** Klasik görüntü işlemeyle "kırmızı dolgu + ortada
yatay beyaz yazı" kontrolü denendi (`src/dur_check.py`). Uzaktaki küçük DUR levhalarında harfler
okunamadığı için gerçek DUR'ların yaklaşık üçte biri elendi. FIAT logosu da beyaz yazılı kırmızı
bir daire olduğu için kontrolü geçti. Bu yöntem kullanılmadı.

**Uygulanan çözüm (iki adım).**
1. **DUR'a özel güven eşiği.** "Dur" gösterilmesi için iz güveninin en az %75 olması gerekiyor.
   Kayıtlı izlerde yanlış "Dur"ların yarısının güveni %25–72 arasındaydı, gerçek DUR izlerinin
   neredeyse hepsi %78'in üstündeydi.
2. **Zor negatif örneklerle eğitim.** Kullanıcı videosunun ilk 5 dakikasındaki 21 yanlış "Dur"
   izi (86 kesit) ve diğer videolardan 5 kesit "Levha değil" örneği olarak eklendi.
   - Videonun 5–10. dakikaları test için ayrıldı: 10 yanlış iz ve 2 gerçek DUR.
   - İstanbul test videosundan hiçbir kesit eğitime eklenmedi.

**Sonuçlar.**

| Ölçüt | Önce | Sonra |
|---|---|---|
| Ayrılan test bölümü: gösterilen yanlış "Dur" | 2/10 | **0/10** |
| Ayrılan test bölümü: gerçek DUR doğru | 2/2 | 1/2 |
| Veri setlerindeki DUR örnekleri (644) | %99,3–100 | %99,3–100 |
| İstanbul test yarısı: bilinen levha doğru | 36/38 | **38/38** |
| İstanbul test yarısı: gösterilen yanlış tespit | 8/25 | 7/25 |
| İstanbul test yarısı: Türk levhası doğru adla | 21/30 | 18/30 |
| ETÜ testi | %99,1 | %97,2 |

Kaybedilen gerçek DUR'un güveni %51'e düştü ve eşiğin altında kaldı. Model DUR konusunda daha
temkinli oldu: yanlışlar belirgin azaldı, bazı Türk levhalarında küçük bir kayıp oldu. Testlerdeki
örnek sayıları küçük olduğu için bu farkların bir kısmı eğitimler arasındaki rastgelelikten de
kaynaklanabilir.

## 9. Sınırlılıklar ve gelecek çalışmalar

- **Veri coğrafyası:** Bütün eğitim verisi Almanya'dan. Türk levhaları deneyi sentetik
  verilerle yapıldı (Bölüm 7). Gerçek fotoğraflarla doğrulanması gerekiyor. Özellikle "yasak
  sonu" levhaları Türkiye'de ince ayar yapılmadan güvenilir biçimde tanınmıyor.
- **43 sınıf:** GTSRB, mavi dikdörtgen yön ve bilgi levhalarını, ek tabelaları ve geçici
  (sarı) levhaları içermiyor. Bölüm 8'deki "Tanınmayan levha" sınıfı bu levhaların çoğunu
  doğru biçimde "tanınmayan" olarak işaretliyor. Ama onlara bir isim vermek için Türkiye'ye özgü
  sınıfların etiketli fotoğraflarla eklenmesi gerekiyor.
- **Küçük tespit veri seti:** GTSDB'de yalnızca 600 eğitim görüntüsü var. Mapillary Traffic
  Sign Dataset gibi daha büyük ve çok ülkeli bir veri seti, tespit recall'unu (0,986)
  artırabilir.
- **Takip:** ByteTrack bir levhayı kısa süre kaybedip yeniden bulursa aynı levha iki kez
  sayılabilir. Uzun süren örtülmelerde (önden geçen bir otobüs gibi) bu durum görülebilir.
- **Gece ve kötü hava:** Veri setlerinde gece, yağmur ve sis görüntüsü çok az.

## 10. Sonuç

Bu projede trafik levhalarını tanıyan iki aşamalı bir sistem geliştirdik ve hocamızın
önerdiği üç yöntemi (CNN, YOLOv8, ResNet) aynı protokolle karşılaştırdık:

- Sınıflandırmada ResNet18 **%99,46**, sıfırdan eğitilen CNN+CLAHE **%99,17**, klasik
  HOG+SVM **%90,32** doğruluğa ulaştı.
- YOLOv8, levhaları **0,986 mAP@0.5** ile buldu.
- İki aşamalı sistem, tek aşamalı 43 sınıflı YOLO'ya göre mAP'i **0,62'den 0,98'e** çıkardı
  ve saniyede yaklaşık **80 kare** işleyerek gerçek zamanlı çalıştı.
- CLAHE'nin etkisi modele bağlı çıktı: küçük CNN'e yardım etti, önceden eğitilmiş ResNet'e
  belirgin bir katkı yapmadı. Bu sonuca ancak deneyleri tekrarlayarak ulaşabildik.
- Sentetik Türk levhası testinde ResNet18 hiç değiştirilmeden **%91** doğruluğa ulaştı.
  "DUR" levhasını, "STOP" yazısını hiç görmemesine rağmen %100 doğru tanıdı. "Yasak sonu"
  levhaları ise Türkiye'de farklı tasarlandığı için zorlandı. Kısa bir ince ayar sonrasında
  Türk levhalarında %100'e ulaşıldı, Alman levhalarında ise yalnızca 0,3 puanlık bir düşüş
  oldu.
- Türk sahneleriyle yeniden eğitilen tespit modeli, Türk levhalarını bulma oranını %10'dan %93'e
  çıkardı. Sınıflandırıcı 166 sınıfa (118 Türk levhası ve panosu, 3 trafik ışığı rengi) genişletildi.
- Gerçek bir İstanbul sürüş videosunda, takip ve "Levha değil" / "Tanınmayan levha" sınıfları
  sayesinde ekranda gösterilen yanlış tespitler %65-76 azaldı. Bilinen levhalardaki başarı da
  korundu. Sistem, paket kontrolü yapan, video oynatıcılı ve kayıt tutan bir masaüstü
  uygulamasına dönüştürüldü.

## Kaynaklar

1. J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition
   Benchmark: A multi-class classification competition.* IJCNN 2011.
2. S. Houben, J. Stallkamp, J. Salmen, M. Schlipsing, C. Igel. *Detection of Traffic Signs
   in Real-World Images: The German Traffic Sign Detection Benchmark.* IJCNN 2013.
3. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
4. J. Redmon, S. Divvala, R. Girshick, A. Farhadi. *You Only Look Once: Unified, Real-Time
   Object Detection.* CVPR 2016.
5. G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8.* 2023. https://github.com/ultralytics/ultralytics
6. N. Dalal, B. Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
7. K. Zuiderveld. *Contrast Limited Adaptive Histogram Equalization.* Graphics Gems IV, 1994.
8. C. Szegedy ve diğerleri. *Rethinking the Inception Architecture for Computer Vision*
   (etiket yumuşatma). CVPR 2016.
9. Wikimedia Commons, "SVG road signs of Turkey" kategorileri. Çizimler: Gigillo83,
   มองโกเลีย๔๔, Fry1989. CC BY-SA 4.0. https://commons.wikimedia.org/wiki/Category:Diagrams_of_road_signs_of_Turkey
10. Gökhan E. *Trafik işaretleri veriseti* (v1). Roboflow Universe, 2021. CC BY 4.0.
    https://universe.roboflow.com/gokhan-e/trafik-isaretleri-veriseti
