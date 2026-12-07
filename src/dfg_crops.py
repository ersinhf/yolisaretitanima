"""DFG (Slovenya) görüntülerinden levha kesitlerini çıkarır.

7,5 GB'lık JPEGImages.tar.bz2 diske açılmadan akış olarak okunur; yalnızca bizim sınıflarımıza eşlenen
(external_mapping.DFG_TO_OURS) ve en az 20 px'lik levhalar kesilir. Kesit, diğer kaynaklardaki gibi sıkı
dış kutudur; en uzun kenar en fazla 160 px. DFG'nin eğitim bölümü bizde eğitime, test bölümü doğrulamaya gider.

Kategori arşivindeki hazır kesitler kullanılmıyor: onlarda levhanın dışı siyaha boyanmış, bizim
kesitlerimizde ise arka plan var.

Kullanım:  python src/dfg_crops.py
Çıktı:     data/dfg/kesitler/{train,val}/<sınıf no>/<görüntü>_<nesne>.png, data/dfg/kesitler/ozet.json
"""
import collections
import json
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classes import CLASS_NAMES  # noqa: E402
from external_mapping import DFG_TO_OURS  # noqa: E402

DFG = ROOT / "data" / "dfg"
OUT = DFG / "kesitler"
MIN_PX, MAX_SIDE = 20, 160


def main():
    wanted = collections.defaultdict(list)       # dosya adı -> [(bölüm, sınıf, kutu, nesne no)]
    for split, our_split in (("train", "train"), ("test", "val")):
        d = json.load(open(DFG / "etiket" / f"{split}.json", encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in d["categories"]}
        files = {im["id"]: im["file_name"] for im in d["images"]}
        for a in d["annotations"]:
            name = DFG_TO_OURS.get(cats[a["category_id"]])
            x, y, w, h = a["bbox"]
            if name is None or a.get("ignore") or min(w, h) < MIN_PX:
                continue
            wanted[files[a["image_id"]]].append((our_split, CLASS_NAMES.index(name), (x, y, w, h), a["id"]))
    print(f"{sum(map(len, wanted.values()))} levha, {len(wanted)} görüntü", flush=True)

    got, per_cls, seen = collections.Counter(), collections.Counter(), 0
    with tarfile.open(DFG / "indir" / "JPEGImages.tar.bz2", "r|bz2") as tar:
        for m in tar:
            fname = Path(m.name).name
            if not m.isfile() or fname not in wanted:
                continue
            img = cv2.imdecode(np.frombuffer(tar.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            H, W = img.shape[:2]
            for split, cls, (x, y, w, h), aid in wanted.pop(fname):
                x1, y1, x2, y2 = max(0, int(x)), max(0, int(y)), min(W, int(round(x + w))), min(H, int(round(y + h)))
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                s = MAX_SIDE / max(crop.shape[:2])
                if s < 1:
                    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                                      interpolation=cv2.INTER_AREA)
                out = OUT / split / str(cls)
                out.mkdir(parents=True, exist_ok=True)
                ok, buf = cv2.imencode(".png", crop)
                if ok:
                    buf.tofile(str(out / f"{Path(fname).stem}_{aid}.png"))
                    got[split] += 1
                    per_cls[cls] += 1
            seen += 1
            if seen % 500 == 0:
                print(f"{seen} görüntü işlendi, {sum(got.values())} kesit", flush=True)
            if not wanted:
                break
    summary = {"bolum": dict(got), "sinif": {CLASS_NAMES[c]: n for c, n in sorted(per_cls.items())},
               "bulunamayan_goruntu": len(wanted)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ozet.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary["bolum"]), len(per_cls), "sınıf; bulunamayan görüntü", len(wanted))


if __name__ == "__main__":
    main()
