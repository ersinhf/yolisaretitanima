"""Kırmızı çerçeve kontrolü: klasik görüntü işleme ile yanlış tespit eleme.

Kırmızı çerçeveli bir sınıf (hız sınırı, yasak, uyarı üçgeni, yol ver) tahmin edildiğinde,
kesitin dış bandında gerçekten kırmızı bir çerçeve var mı diye bakılır. Logolar, tabelalar ve
lambalar şekil olarak levhaya benzese de bu çerçeveyi nadiren taşır.

Yöntem
  1. Kesit 64x64'e getirilir, HSV'ye çevrilir. Kırmızı: hue 0-10 veya 160-180, yeterli doygunluk
     ve parlaklık (karanlık görüntüler için eşikler düşük tutulur).
  2. Levhanın biçimine göre bant maskesi: daire -> dış halka; üçgen -> kenar bandı;
     ters üçgen (yol ver) -> ters üçgenin kenar bandı.
  3. Bant 16 açısal dilime bölünür; kırmızı içeren dilimlerin oranı = "kapsama".
     Kapsama, levhanın bir kısmı kapalı olsa da kararlıdır.
"""
import cv2
import numpy as np

from classes import CATEGORIES, CLASS_NAMES

S = 64
_c = np.arange(S) - (S - 1) / 2
_YY, _XX = np.meshgrid(_c, _c, indexing="ij")
_R = np.sqrt(_XX ** 2 + _YY ** 2) / (S / 2)
_ANG = ((np.arctan2(_YY, _XX) + np.pi) / (2 * np.pi) * 16).astype(int) % 16


def _poly_band(pts, width=0.2):
    outer = np.zeros((S, S), np.uint8)
    cv2.fillPoly(outer, [np.int32(np.array(pts) * (S - 1))], 1)
    cen = np.mean(pts, 0)
    inner_pts = cen + (np.array(pts) - cen) * (1 - 2.2 * width)
    inner = np.zeros((S, S), np.uint8)
    cv2.fillPoly(inner, [np.int32(inner_pts * (S - 1))], 1)
    return (outer == 1) & (inner == 0)


BANDS = {
    "daire": (_R >= 0.66) & (_R <= 1.0),
    "ucgen": _poly_band([(0.5, 0.02), (0.98, 0.95), (0.02, 0.95)]),
    "ters_ucgen": _poly_band([(0.02, 0.05), (0.98, 0.05), (0.5, 0.98)]),
}

# Kırmızı çerçeveli sınıflar ve biçimleri (düz kırmızı zeminli DUR ve Girişi olmayan yol hariç)
_NO_RING = {"Girişi olmayan yol", "Okul bölgesi hız sınırı", "Dur", "Hız bölgesi sonu"}
SHAPE = {}
for _cat, _shape in (("Hız sınırı", "daire"), ("Yasaklama", "daire"), ("Tehlike uyarısı", "ucgen")):
    for _c_id in CATEGORIES[_cat]:
        if CLASS_NAMES[_c_id] not in _NO_RING:
            SHAPE[_c_id] = _shape
SHAPE[CLASS_NAMES.index("Yol ver")] = "ters_ucgen"


def red_mask(rgb64):
    """Gevşek kırmızı tanımı: alacakaranlıkta, ters ışıkta ve solmuş levhalarda kırmızı çerçeve
    pembe/soluk görünür; katı eşikler (S>=55) gerçek levhaların %11'inde hiç kırmızı bulamıyordu."""
    hsv = cv2.cvtColor(rgb64, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return ((h <= 12) | (h >= 155)) & (s >= 30) & (v >= 25)


def ring_coverage(crop_rgb, shape, sector_min=0.12):
    """Bantta kırmızı içeren açısal dilimlerin oranı (0-1)."""
    img = cv2.resize(crop_rgb, (S, S), interpolation=cv2.INTER_AREA)
    red = red_mask(img)
    band = BANDS[shape]
    hit = 0
    used = 0
    for k in range(16):
        m = band & (_ANG == k)
        n = m.sum()
        if n < 3:
            continue
        used += 1
        hit += red[m].mean() >= sector_min
    return hit / max(used, 1)
