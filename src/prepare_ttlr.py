"""TTLR v2 (Fırat Üniversitesi Türk trafik ışığı veri seti) görüntülerini tespit eğitimine hazırlar.

Neden: tespit modeli eğitimde az sayıda büyük ışık gördü; yakındaki (100+ piksel) ışıkları kaçırıyor.
TTLR v2'de Türkiye'de çekilmiş 401 görüntüde 894 ışık var; kasanın tamamı etiketli (bizim biçimimiz).

Ne yapar:
  - data/ttlr_v2/ham/{train,test}.csv kutularını tek sınıflı YOLO etiketine çevirir
  - TTLR yalnızca ışıkları etiketlemiş; görüntülerdeki levhalar etiketsiz. Bunlar eğitimde "arka plan"
    sayılmasın diye mevcut modelle bulunur ve etikete eklenir (det_conf >= 0.4, sınıflandırıcı "Levha
    değil"/"Tanınmayan" demiyor, hiçbir ışık kutusuyla çakışmıyor). Kontrol için ttlr_v2/sozde_levha.jpg.
  - light_*.jpg dizisi (eğitimde 46, testte 12 görüntü) atlanır: etiketleri görüntülerle uyuşmuyor,
    kutular ışığın yanına, boş gökyüzüne ya da zemine düşüyor.
  - TTLR eğitiminden 40 görüntü doğrulamaya ayrılır; TTLR testi (68 görüntü) hiç eğitime girmez.
  - data/det_tr_ttlr.yaml: det_tr eğitimi + TTLR eğitimi (3 kez), det_tr doğrulaması + 40 TTLR,
    test = det_tr testi. data/ttlr_v2/test.yaml: yalnızca TTLR testi.

Kullanım:  python src/prepare_ttlr.py
Kaynak: I. Kılıç, G. Aydın, "Traffic Lights Detection and Recognition with New Benchmark Datasets Using
Deep Learning and TensorFlow Object Detection API", Traitement du Signal 39(5), 2022.
"""
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pipeline import TrafficSignRecognizer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SRC = DATA / "ttlr_v2" / "ham"
OUT = DATA / "ttlr_v2"
N_VAL = 40
REPEAT = 3


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    # Sözde etiketler TTLR'yi hiç görmemiş tespit modeliyle bulunur (kendi eğitim verisini etiketlemesin)
    rec = TrafficSignRecognizer(detector="yolo_1cls_tr", classifier="resnet18_ret_tr", similarity=True)
    gt = defaultdict(list)
    for split in ("train", "test"):
        for r in csv.DictReader(open(SRC / f"{split}.csv", encoding="utf-8")):
            if r["file"].startswith("light_"):
                continue
            gt[(split, r["file"])].append(tuple(int(float(r[k])) for k in ("xmin", "ymin", "xmax", "ymax")))
    train_files = sorted(f for s, f in gt if s == "train")
    random.Random(42).shuffle(train_files)
    val_set = set(train_files[:N_VAL])
    for d in ("images", "labels"):
        for s in ("train", "val", "test"):
            p = OUT / d / s
            shutil.rmtree(p, ignore_errors=True)
            p.mkdir(parents=True)
    stats = defaultdict(int)
    samples = []
    for (split, f), lights in sorted(gt.items()):
        dst = "test" if split == "test" else "val" if f in val_set else "train"
        img = cv2.imread(str(SRC / split / f))
        H, W = img.shape[:2]
        boxes = list(lights)
        if dst != "test":                  # test etiketleri yalnızca TTLR'nin kendi ışıkları kalır
            for d in rec(img, keep_rejected=True):
                if d.det_conf < 0.4 or d.class_id in (43, 44):
                    continue
                if any(iou(d.box, b) >= 0.3 for b in lights):
                    continue
                boxes.append(tuple(d.box))
                stats["sozde"] += 1
                if len(samples) < 60:
                    x1, y1, x2, y2 = d.box
                    c = img[y1:y2, x1:x2]
                    samples.append(cv2.resize(c, (int(64 * c.shape[1] / c.shape[0]) or 1, 64)))
        stats[f"isik_{dst}"] += len(lights)
        stats[f"goruntu_{dst}"] += 1
        stem = Path(f).stem
        shutil.copy(SRC / split / f, OUT / "images" / dst / f)
        (OUT / "labels" / dst / f"{stem}.txt").write_text("".join(
            f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"
            for x1, y1, x2, y2 in boxes), encoding="utf-8")
    if samples:
        rows = [np.hstack(samples[i:i + 15]) for i in range(0, len(samples), 15)]
        w = max(r.shape[1] for r in rows)
        cv2.imwrite(str(OUT / "sozde_levha.jpg"),
                    np.vstack([cv2.copyMakeBorder(r, 2, 2, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]))

    det = DATA / "det_tr"
    lines = [p.as_posix() for p in sorted((det / "images" / "train").glob("*.*"))]
    lines += [p.as_posix() for p in sorted((OUT / "images" / "train").glob("*.*"))] * REPEAT
    (DATA / "det_tr_ttlr_train.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    vlines = [p.as_posix() for p in sorted((det / "images" / "val").glob("*.*"))]
    vlines += [p.as_posix() for p in sorted((OUT / "images" / "val").glob("*.*"))]
    (DATA / "det_tr_ttlr_val.txt").write_text("\n".join(vlines) + "\n", encoding="utf-8")
    (DATA / "det_tr_ttlr.yaml").write_text(
        f"path: {DATA.as_posix()}\ntrain: det_tr_ttlr_train.txt\nval: det_tr_ttlr_val.txt\n"
        f"test: det_tr/images/test\nnames:\n  0: \"levha\"\n", encoding="utf-8")
    (OUT / "test.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n  0: \"levha\"\n", encoding="utf-8")
    stats["egitim_satiri"] = len(lines)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
