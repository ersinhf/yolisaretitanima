"""GTSDB'yi indirir ve YOLO formatına çevirir.

GTSDB: 900 adet 1360x800 sahne görüntüsü, gt.txt içinde "dosya;x1;y1;x2;y2;sınıf".
Standart bölüm: 00000-00599 eğitim, 00600-00899 test. Eğitimdeki her 10. görüntü doğrulama.

İki veri seti üretilir:
  data/gtsdb_1cls   - tek sınıf ("levha"): iki aşamalı sistemde YOLO yalnızca yer bulur
  data/gtsdb_43cls  - 43 sınıf: tek aşamalı YOLO ile karşılaştırma için

Kullanım:  python src/prepare_gtsdb.py
"""
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
from tqdm import tqdm

from classes import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
W, H = 1360, 800


def download():
    zpath = DATA / "FullIJCNN2013.zip"
    raw = DATA / "gtsdb_raw"
    if (raw / "FullIJCNN2013" / "gt.txt").exists():
        return raw / "FullIJCNN2013"
    if not zpath.exists():
        print("GTSDB indiriliyor (~1.6 GB)...")
        with urllib.request.urlopen(URL) as r, open(zpath, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            with tqdm(total=total, unit="B", unit_scale=True) as bar:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    return raw / "FullIJCNN2013"


def split_of(idx):
    """0-599 eğitim havuzu (her 10. görüntü doğrulamaya), 600-899 test (standart bölüm)."""
    if idx >= 600:
        return "test"
    return "val" if idx % 10 == 9 else "train"


def main():
    src = download()
    boxes = defaultdict(list)
    for line in (src / "gt.txt").read_text().splitlines():
        fname, x1, y1, x2, y2, c = line.strip().split(";")
        boxes[fname].append((int(x1), int(y1), int(x2), int(y2), int(c)))

    for variant in ("1cls", "43cls"):
        out = DATA / f"gtsdb_{variant}"
        if out.exists():
            shutil.rmtree(out)
        for s in ("train", "val", "test"):
            (out / "images" / s).mkdir(parents=True)
            (out / "labels" / s).mkdir(parents=True)

    for i in tqdm(range(900), desc="YOLO formatına çevriliyor"):
        fname = f"{i:05d}.ppm"
        s = split_of(i)
        img = cv2.imread(str(src / fname))
        for variant in ("1cls", "43cls"):
            out = DATA / f"gtsdb_{variant}"
            cv2.imwrite(str(out / "images" / s / f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lines = []
            for x1, y1, x2, y2, c in boxes.get(fname, []):
                xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                cls = 0 if variant == "1cls" else c
                lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            # Levhasız görüntüler de eğitimde kalır (boş etiket = arka plan örneği)
            (out / "labels" / s / f"{i:05d}.txt").write_text("\n".join(lines))

    for variant, names in (("1cls", ["levha"]), ("43cls", CLASS_NAMES)):
        out = DATA / f"gtsdb_{variant}"
        yaml = [f"path: {out.as_posix()}", "train: images/train", "val: images/val",
                "test: images/test", "names:"]
        yaml += [f"  {k}: \"{n}\"" for k, n in enumerate(names)]
        (out / "data.yaml").write_text("\n".join(yaml), encoding="utf-8")

    n_boxes = {s: 0 for s in ("train", "val", "test")}
    sizes = []
    for fname, bl in boxes.items():
        n_boxes[split_of(int(fname[:5]))] += len(bl)
        sizes += [max(x2 - x1, y2 - y1) for x1, y1, x2, y2, _ in bl]
    print(f"Levha sayısı: {n_boxes}")
    sizes.sort()
    print(f"Levha boyutu (piksel) min {sizes[0]}, medyan {sizes[len(sizes) // 2]}, maks {sizes[-1]}")


if __name__ == "__main__":
    main()
