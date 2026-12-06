"""Uçtan uca sistemleri GTSDB test setinde (300 sahne görüntüsü) karşılaştırır.

Bir tahmin, aynı sınıftaki bir gerçek levhayla IoU >= 0.5 örtüşüyorsa doğrudur.
Karşılaştırılan sistemler:
  - YOLOv8 tek aşamalı (43 sınıf)
  - YOLOv8 (tek sınıf) + CNN / CNN+CLAHE / ResNet18 / ResNet18+CLAHE

Kullanım:  python src/evaluate_pipeline.py
Çıktılar:  outputs/pipeline/karsilastirma.json, ornek_*.jpg
"""
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pipeline import TrafficSignRecognizer

ROOT = Path(__file__).resolve().parent.parent
TEST_IMG = ROOT / "data" / "gtsdb_43cls" / "images" / "test"
TEST_LBL = ROOT / "data" / "gtsdb_43cls" / "labels" / "test"
OUT = ROOT / "outputs" / "pipeline"
W, H = 1360, 800


def load_gt():
    gt = {}
    for p in sorted(TEST_LBL.glob("*.txt")):
        items = []
        for line in p.read_text().splitlines():
            c, xc, yc, w, h = map(float, line.split())
            items.append((int(c), ((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H)))
        gt[p.stem] = items
    return gt


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def match(preds, gt, thr=0.5):
    """preds: {img: [(cls, score, box)]} -> skora göre sıralı [(cls, score, tp)]"""
    flat = [(img, c, s, b) for img, ps in preds.items() for c, s, b in ps]
    flat.sort(key=lambda t: -t[2])
    used = defaultdict(set)
    out = []
    for img, c, s, b in flat:
        best, best_j = thr, -1
        for j, (gc, gb) in enumerate(gt.get(img, [])):
            if gc == c and j not in used[img]:
                v = iou(b, gb)
                if v >= best:
                    best, best_j = v, j
        if best_j >= 0:
            used[img].add(best_j)
        out.append((c, s, best_j >= 0))
    return out


def average_precision(tp, n_gt):
    if n_gt == 0:
        return None
    if len(tp) == 0:
        return 0.0
    tp = np.array(tp, dtype=float)
    ctp = np.cumsum(tp)
    rec = ctp / n_gt
    prec = ctp / np.arange(1, len(tp) + 1)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(preds, gt, score_thr=0.5):
    matched = match(preds, gt)
    n_gt = defaultdict(int)
    for items in gt.values():
        for c, _ in items:
            n_gt[c] += 1
    aps = {}
    for c in n_gt:
        tp = [t for k, s, t in matched if k == c]
        aps[c] = average_precision(tp, n_gt[c])
    sel = [t for _, s, t in matched if s >= score_thr]
    tp = sum(sel)
    total_gt = sum(n_gt.values())
    p = tp / len(sel) if sel else 0
    r = tp / total_gt
    return {
        "mAP50": float(np.mean(list(aps.values()))),
        f"precision@{score_thr}": p, f"recall@{score_thr}": r,
        f"f1@{score_thr}": 2 * p * r / (p + r) if p + r else 0,
        "gt_levha": total_gt, "dogru": int(tp), "toplam_tahmin": len(sel),
    }


def run_two_stage(classifier, images):
    rec = TrafficSignRecognizer(detector="yolo_1cls", classifier=classifier, det_conf=0.01)
    preds, times = {}, []
    rec(images[0][1])  # ısınma
    for name, img in images:
        t = time.perf_counter()
        dets = rec(img)
        times.append((time.perf_counter() - t) * 1000)
        preds[name] = [(d.class_id, d.score, d.box) for d in dets]
    return preds, float(np.median(times)), rec


def run_single_stage(images):
    m = YOLO(str(ROOT / "models" / "yolo_43cls.pt"))
    preds, times = {}, []
    m.predict(images[0][1], imgsz=1280, conf=0.01, verbose=False)
    for name, img in images:
        t = time.perf_counter()
        r = m.predict(img, imgsz=1280, conf=0.01, verbose=False)[0]
        times.append((time.perf_counter() - t) * 1000)
        preds[name] = [(int(c), float(s), tuple(b)) for b, s, c in
                       zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]
    return preds, float(np.median(times))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = load_gt()
    images = [(p.stem, cv2.imread(str(p))) for p in sorted(TEST_IMG.glob("*.jpg"))]
    results = {}

    if (ROOT / "models" / "yolo_43cls.pt").exists():
        preds, ms = run_single_stage(images)
        results["YOLOv8 tek aşamalı (43 sınıf)"] = {**evaluate(preds, gt), "ms_goruntu": ms}

    rec = None
    for clf in ("cnn", "cnn_clahe", "resnet18", "resnet18_clahe"):
        if not (ROOT / "models" / f"{clf}.pt").exists():
            continue
        preds, ms, r = run_two_stage(clf, images)
        results[f"YOLOv8 + {clf}"] = {**evaluate(preds, gt), "ms_goruntu": ms}
        if clf == "resnet18":
            rec = r

    # Tespit aşamasının kendi başarısı (sınıftan bağımsız)
    agnostic_gt = {k: [(0, b) for _, b in v] for k, v in gt.items()}
    det = YOLO(str(ROOT / "models" / "yolo_1cls.pt"))
    preds = {}
    for name, img in images:
        r0 = det.predict(img, imgsz=1280, conf=0.01, verbose=False)[0]
        preds[name] = [(0, float(s), tuple(b)) for b, s in zip(r0.boxes.xyxy.tolist(), r0.boxes.conf.tolist())]
    results["Yalnızca tespit (sınıfsız)"] = evaluate(preds, agnostic_gt)

    (OUT / "karsilastirma.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, v in results.items():
        print(f"{k:35s} mAP50 {v['mAP50']:.3f}  P {v['precision@0.5']:.3f}  R {v['recall@0.5']:.3f}  "
              f"F1 {v['f1@0.5']:.3f}  {v.get('ms_goruntu', 0):.1f} ms")

    # Örnek görseller: en çok levha içeren test görüntüleri
    if rec is not None:
        rec.det_conf = 0.25
        busiest = sorted(images, key=lambda t: -len(gt.get(t[0], [])))[:6]
        for name, img in busiest:
            dets = rec(img)
            cv2.imwrite(str(OUT / f"ornek_{name}.jpg"), rec.draw(img, dets, min_score=0.3))


if __name__ == "__main__":
    main()
