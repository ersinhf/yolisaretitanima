"""Görüntü işleme adımları ve GTSRB önbelleği.

Ham GTSRB görüntüleri farklı boyutlarda ve sınırlayıcı kutunun etrafında ~%10 kenar
payıyla gelir. Burada:
  1. Kenar payı, CSV'deki ROI koordinatlarıyla kırpılır
  2. (İsteğe bağlı) CLAHE ile kontrast iyileştirilir
  3. Sabit boyuta getirilir
  4. Tamamı tek bir .npz dosyasına yazılır (eğitim sırasında diskten okuma olmaz)
"""
import csv
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "cache"


# --------------------------------------------------------------------------- #
# Görüntü işleme fonksiyonları (pipeline ve demo da bunları kullanır)
# --------------------------------------------------------------------------- #
def apply_clahe(rgb, clip=8.0, grid=4):
    """CLAHE: LAB uzayının yalnızca L (parlaklık) kanalına uygulanır, renkler korunur.

    clip=8: Levha görüntüleri küçük olduğundan (4x4 bölgenin her biri ~12x12 piksel)
    OpenCV'nin varsayılanına yakın clip=2 çok karanlık görüntülerde neredeyse etkisiz kalıyor.
    Parametre seçimi için outputs/eda/6_clahe_parametre.png'ye bakın.
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def prepare_crop(rgb, size, use_clahe):
    """Kırpılmış bir levha görüntüsünü modele girecek hale getirir.

    Önce sabit boyuta getirilir, sonra CLAHE uygulanır: böylece CLAHE bölgeleri
    her görüntüde aynı piksel sayısını kapsar ve etki girdi boyutundan bağımsız olur.
    """
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    if use_clahe:
        rgb = apply_clahe(rgb)
    return rgb


# --------------------------------------------------------------------------- #
# GTSRB okuma
# --------------------------------------------------------------------------- #
def _gtsrb_dir():
    return DATA / "gtsrb"


def _read_roi_csv(csv_path):
    """GTSRB CSV: Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"""
    rows = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            rows[r["Filename"]] = (int(r["Roi.X1"]), int(r["Roi.Y1"]),
                                   int(r["Roi.X2"]), int(r["Roi.Y2"]), int(r["ClassId"]))
    return rows


def list_split(split):
    """[(yol, sınıf, iz_kimliği, roi)] listesi döndürür. iz_kimliği test için None'dır."""
    base = _gtsrb_dir() / "GTSRB"
    items = []
    if split == "train":
        for cls_dir in sorted((base / "Training").iterdir()):
            if not cls_dir.is_dir():
                continue
            rois = _read_roi_csv(next(cls_dir.glob("GT-*.csv")))
            for fname, (x1, y1, x2, y2, cid) in rois.items():
                track = f"{cid:02d}_{fname.split('_')[0]}"
                items.append((cls_dir / fname, cid, track, (x1, y1, x2, y2)))
    else:
        rois = _read_roi_csv(_gtsrb_dir() / "GT-final_test.csv")
        img_dir = base / "Final_Test" / "Images"
        for fname, (x1, y1, x2, y2, cid) in sorted(rois.items()):
            items.append((img_dir / fname, cid, None, (x1, y1, x2, y2)))
    return items


def build_cache(size, use_clahe):
    """Eğitim ve test setlerini kırpıp boyutlandırır, .npz olarak kaydeder."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"gtsrb_{size}{'_clahe' if use_clahe else ''}.npz"
    if out.exists():
        return out
    arrays = {}
    for split in ("train", "test"):
        items = list_split(split)
        X = np.empty((len(items), size, size, 3), dtype=np.uint8)
        y = np.empty(len(items), dtype=np.int64)
        tracks = []
        for i, (p, cid, track, (x1, y1, x2, y2)) in enumerate(
                tqdm(items, desc=f"{split} {size}px clahe={use_clahe}")):
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            crop = img[y1:y2 + 1, x1:x2 + 1]
            X[i] = prepare_crop(crop, size, use_clahe)
            y[i] = cid
            tracks.append(track or "")
        arrays[f"X_{split}"] = X
        arrays[f"y_{split}"] = y
        arrays[f"tracks_{split}"] = np.array(tracks)
    np.savez(out, **arrays)
    return out


def load_cache(size, use_clahe, val_ratio=0.2, seed=42):
    """Önbelleği yükler ve eğitim setini İZLERE göre eğitim/doğrulama olarak böler.

    Aynı levhanın ardışık kareleri ya hep eğitimde ya hep doğrulamada olur;
    böylece doğrulama başarısı şişmez (veri sızıntısı engellenir).
    """
    d = np.load(build_cache(size, use_clahe))
    X, y, tracks = d["X_train"], d["y_train"], d["tracks_train"]
    rng = np.random.default_rng(seed)
    val_mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        cls_tracks = np.unique(tracks[y == c])
        rng.shuffle(cls_tracks)
        n_val = max(1, int(round(len(cls_tracks) * val_ratio)))
        val_mask |= np.isin(tracks, cls_tracks[:n_val])
    return {
        "train": (X[~val_mask], y[~val_mask]),
        "val": (X[val_mask], y[val_mask]),
        "test": (d["X_test"], d["y_test"]),
    }


if __name__ == "__main__":
    for s in (48, 112):
        for c in (False, True):
            print(build_cache(s, c))
