"""GTSDB ve ETÜ görüntülerindeki etiketsiz trafik ışıklarını otomatik etiketler (yarı otomatik etiketleme).

Neden: GTSDB ve ETÜ yalnızca levhaları etiketlemiş; sahnelerdeki trafik ışıkları etiketsiz. Tespit
modeli bu görüntülerle eğitilirken ışıklar "arka plan" olarak öğretiliyor ve uzaktaki ışıklara çok
düşük güven veriyordu. Bu betik mevcut modelle ışık adaylarını bulur:
  - tespit modeli düşük eşikle (0.03) iki ölçekte çalışır
  - sınıflandırıcı kutuya toplamda en az %85 "ışık" (kırmızı+sarı+yeşil) demeli
  - kutu dikey olmalı (yükseklik >= 1.3 x genişlik) ve görüntünün üst %60'ında olmalı
Bulunan kutular data/isik_sozde_etiket.json'a yazılır ve prepare_detector_tr.py bunları etikete ekler.
Kesitlerin bir örneği gözle kontrol için data/isik_sozde_etiket.jpg'ye çizilir.

Kullanım:  python src/pseudo_label_lights.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

from classes import CATEGORIES
from pipeline import TrafficSignRecognizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LIGHTS = CATEGORIES["Trafik ışığı"]
SOURCES = [("gtsdb", DATA / "gtsdb_1cls" / "images" / s) for s in ("train", "val", "test")] + \
          [("etu", DATA / "etu_tr" / s / "images") for s in ("train", "valid", "test")]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    rec = TrafficSignRecognizer(classifier="resnet18_ret_tr")
    out, samples = {}, []
    for kind, d in SOURCES:
        n = 0
        for img_path in sorted(d.glob("*.*")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            H, W = img.shape[:2]
            cands = []
            for imgsz in (1280, 1920):
                r = rec.detector.predict(img, imgsz=imgsz, conf=0.03, verbose=False)[0]
                cands += [tuple(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()]
            keep = []
            for b in cands:
                x1, y1, x2, y2 = b
                w, h = x2 - x1, y2 - y1
                if h < 10 or h < 1.3 * w or y2 > H * 0.6 or any(iou(b, k) > 0.4 for k in keep):
                    continue
                crop = cv2.cvtColor(img[int(y1):int(y2), int(x1):int(x2)], cv2.COLOR_BGR2RGB)
                p = rec.classify_probs([crop])[0]
                if p[LIGHTS].sum() >= 0.85:
                    keep.append(b)
                    if len(samples) < 120:
                        samples.append(cv2.resize(img[int(y1):int(y2), int(x1):int(x2)], (30, 80)))
            if keep:
                out[f"{kind}/{img_path.stem}"] = [[x1 / W, y1 / H, x2 / W, y2 / H] for x1, y1, x2, y2 in keep]
                n += len(keep)
        print(f"{kind} {d.parent.name}/{d.name}: {n} ışık", flush=True)
    (DATA / "isik_sozde_etiket.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    if samples:
        while len(samples) % 20:
            samples.append(np.zeros((80, 30, 3), np.uint8))
        sheet = np.vstack([np.hstack(samples[i:i + 20]) for i in range(0, len(samples), 20)])
        cv2.imwrite(str(DATA / "isik_sozde_etiket.jpg"), sheet)
    print(f"{sum(len(v) for v in out.values())} ışık, {len(out)} görüntü -> data/isik_sozde_etiket.json")


if __name__ == "__main__":
    main()
