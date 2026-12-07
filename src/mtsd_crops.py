"""İndirilen MTSD görüntülerinden levha kesitlerini çıkarır.

Kesit: levhanın dış kutusu (diğer kaynaklardaki gibi sıkı kutu), en uzun kenarı en fazla 160 px'e
küçültülür. MTSD'nin kendi train/val ayrımı korunur.

Kullanım:  python src/mtsd_crops.py
Çıktı:     data/mtsd/kesitler/{train,val}/<sınıf no>/<görüntü>_<nesne>.png
           data/mtsd/kesitler/ozet.json
"""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classes import CLASS_NAMES  # noqa: E402
from external_mapping import MTSD_TO_OURS  # noqa: E402
from mtsd_fetch import ANN, IMG_DIR, MTSD, test_keys, usable  # noqa: E402

OUT = MTSD / (sys.argv[1] if len(sys.argv) > 1 else "kesitler")
MAX_SIDE = 160


def main():
    split = {}
    for s in ("train", "val"):
        for line in open(MTSD / "mtsd_v2_fully_annotated" / "splits" / f"{s}.txt"):
            split[line.strip()] = s
    cap = json.loads(sorted(MTSD.glob("secilen_cap*.json"))[-1].read_text(encoding="utf-8"))
    got, per_cls = collections.Counter(), collections.Counter()
    skip = test_keys() if OUT.name != "test_kesitler" else set()   # çapraz test görüntüleri eğitime girmez
    for key in cap["goruntuler"]:
        p = IMG_DIR / f"{key}.jpg"
        if key in skip:
            continue
        if not p.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        d = json.load(open(ANN / f"{key}.json", encoding="utf-8"))
        for o in d["objects"]:
            if not usable(o):
                continue
            cls = CLASS_NAMES.index(MTSD_TO_OURS[o["label"]])
            b = o["bbox"]
            x1, y1 = max(0, int(b["xmin"])), max(0, int(b["ymin"]))
            x2, y2 = min(W, int(round(b["xmax"]))), min(H, int(round(b["ymax"])))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            s = MAX_SIDE / max(crop.shape[:2])
            if s < 1:
                crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                                  interpolation=cv2.INTER_AREA)
            d_out = OUT / split.get(key, "train") / str(cls)
            d_out.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".png", crop)
            if ok:
                buf.tofile(str(d_out / f"{key}_{o['key']}.png"))
                got[split.get(key, "train")] += 1
                per_cls[cls] += 1
    summary = {"bolum": dict(got), "sinif": {CLASS_NAMES[c]: n for c, n in sorted(per_cls.items())}}
    (OUT / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["bolum"]), len(per_cls), "sınıf")


if __name__ == "__main__":
    main()
