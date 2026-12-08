"""TTLR v2 trafik ışıklarından sınıflandırıcı kesitleri çıkarır (kırmızı/sarı/yeşil -> 163/164/165).

Kesit, uygulamada görüleceği gibi tespit modelinin kutusundan alınır: ışığa IoU >= 0.5 ile oturan
tespit yoksa ışık alınmaz (bu durumdaki etiket kutularının çoğu ışığın yanına kaymış, boş zemine düşüyor). Ok'lu ışıklar rengine göre sınıflanır;
kırmızı+sarı birlikte yanan ışıklar (13-16) için sınıf olmadığından alınmaz.
TTLR test görüntüleri kullanılmaz (yalnızca değerlendirme). light_*.jpg dizisinin etiketleri görüntüyle
uyuşmuyor (kutular boş zemine düşüyor), bu görüntüler atlanır.

Önce:      python src/prepare_ttlr.py   (data/ttlr_v2/images/{train,val})
Kullanım:  python src/ttlr_crops.py [--detector yolo_1cls_tr_ttlr]
Çıktı:     data/ttlr_v2/kesitler/{train,val}/<sınıf>/*.png
"""
import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "data" / "ttlr_v2"
COLOR = {1: 163, 4: 163, 5: 163, 6: 163, 2: 164, 7: 164, 8: 164, 9: 164, 3: 165, 10: 165, 11: 165, 12: 165}
MIN_PX = 12


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="yolo_1cls_tr_ttlr")
    args = ap.parse_args()
    det = YOLO(str(ROOT / "models" / f"{args.detector}.pt"))
    gt = defaultdict(list)
    for r in csv.DictReader(open(T / "ham" / "train.csv", encoding="utf-8")):
        gt[r["file"]].append((int(r["class"]), *[int(float(r[k])) for k in ("xmin", "ymin", "xmax", "ymax")]))
    out = T / "kesitler"
    shutil.rmtree(out, ignore_errors=True)
    stats = Counter()
    for split in ("train", "val"):
        for img_path in sorted((T / "images" / split).glob("*.jpg")):
            if img_path.name.startswith("light_"):
                continue
            boxes = [b for b in gt.get(img_path.name, []) if b[0] in COLOR]
            if not boxes:
                continue
            img = cv2.imread(str(img_path))
            D = det.predict(img, imgsz=1280, conf=0.25, verbose=False)[0].boxes.xyxy.int().tolist()
            for k, (c, *g) in enumerate(boxes):
                best = max(D, key=lambda d: iou(d, g), default=None)
                if best is None or iou(best, g) < 0.5:
                    stats["tespit_yok"] += 1
                    continue
                x1, y1, x2, y2 = best
                if min(x2 - x1, y2 - y1) < MIN_PX:
                    stats["kucuk"] += 1
                    continue
                d = out / split / str(COLOR[c])
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{img_path.stem}_{k}.png"), img[y1:y2, x1:x2])
                stats[(split, COLOR[c])] += 1
    for k, v in sorted(stats.items(), key=str):
        print(k, v)


if __name__ == "__main__":
    main()
