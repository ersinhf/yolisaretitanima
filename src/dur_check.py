"""DUR levhası doğrulaması: klasik görüntü işleme ile yanlış "Dur" tespitlerini eleme.

DUR levhası kırmızı çerçeve kontrolüne (color_check.py) uymaz: çerçevesi değil, içi kırmızıdır.
Yanlış "Dur" tespitleri çoğunlukla kırmızı yuvarlak logolar, stop lambaları ve kırmızı lekeler.
Gerçek bir DUR levhasında:
  1. iç bölgenin büyük kısmı kırmızıdır (dolgu)
  2. ortadaki yatay bantta beyaz "DUR" yazısı vardır ve yazı levhanın genişliğine yayılır
     (sol, orta ve sağ bölmelerin hepsinde beyaz piksel bulunur)
Stop lambasının parlak merkezi ise tek noktada toplanır; logoların ortasında yatay beyaz yazı
bandı yoktur. Eşikler gerçek DUR örnekleri ve yanlış tespitler üzerinde ölçülerek seçildi
(bkz. src/dur_check.py --olc ve rapor Bölüm 8.12).
"""
import cv2
import numpy as np

S = 64
_c = (np.arange(S) - (S - 1) / 2) / (S / 2)
_YY, _XX = np.meshgrid(_c, _c, indexing="ij")
INNER = np.sqrt(_XX ** 2 + _YY ** 2) <= 0.85
BAND = (np.abs(_YY) <= 0.28) & (np.abs(_XX) <= 0.80)            # yazının bulunduğu yatay bant
THIRDS = [BAND & (_XX < -0.27), BAND & (np.abs(_XX) <= 0.27), BAND & (_XX > 0.27)]


def features(crop_rgb):
    img = cv2.resize(crop_rgb, (S, S), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    red = ((h <= 12) | (h >= 155)) & (s >= 50) & (v >= 30)
    # beyaz: düşük doygunluk ve kesitin kendi parlaklığına göre parlak (karanlıkta da çalışsın)
    vref = np.percentile(v[INNER], 90)
    white = (s <= 90) & (v >= max(60, 0.75 * vref))
    red_frac = float(red[INNER].mean())
    white_thirds = [float(white[m].mean()) for m in THIRDS]
    white_out = float(white[INNER & ~BAND].mean())           # bant dışı beyaz (beyaz zeminli logolar)
    return red_frac, white_thirds, white_out


def looks_like_stop(crop_rgb, red_min=0.25, third_min=0.04):
    red_frac, thirds, _ = features(crop_rgb)
    return red_frac >= red_min and min(thirds) >= third_min
