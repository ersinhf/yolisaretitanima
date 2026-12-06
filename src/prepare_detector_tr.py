"""Türk levhalarını da bulan YOLO tespit modeli için veri seti hazırlar (tek sınıf: "levha").

Kaynaklar
  1. GTSDB (Almanya) eğitim/doğrulama görüntüleri - mevcut başarının korunması için
  2. Roboflow "Trafik işaretleri veriseti" (gerçek Türkiye sahneleri). Trafik ışığı kutuları da
     dahildir: ışıklar levhalarla aynı "nesne" sınıfında bulunur, rengini sınıflandırıcı söyler.
  3. ETÜ Trafik Levhaları Veri Kümesi (Türkiye, araç kamerası; çokgen etiketler kutuya çevrilir).
     Refüj başı, dönüş adası, viraj okları gibi panolar ancak bu veriyle bulunabiliyor.
  4. Küçük trafik ışıkları: Roboflow'daki ışıklar çoğunlukla yakından çekilmiş. Uzaktaki (10-40 px)
     ışıkları da bulmak için gerçek ışık kesitleri küçültülüp sahnelerin üst kısmına, direğe asılmış
     gibi 1-3'lü gruplar halinde yapıştırılır. Ayrı bir test bölümü (images/test_isik) GTSDB test
     sahneleri ve Roboflow TEST ışıklarıyla üretilir; eğitimde kullanılan kesitlerle karışmaz.
  5. GTSDB ve ETÜ'deki etiketsiz trafik ışıkları: src/pseudo_label_lights.py ile otomatik etiketlenir
     (data/isik_sozde_etiket.json). Aksi halde bu ışıklar "arka plan" diye öğretilir.
  6. Sentetik sahneler: GTSDB fotoğraflarına Türk levhası çizimleri (mavi kare bilgi levhaları
     dahil) rastgele boyut, açı, perspektif, parlaklık ve bulanıklıkla yapıştırılır.

Test bölümleri: GTSDB testi (images/test), Roboflow testi (images/test_rf) ve ETÜ testi
(images/test_etu), ayrı ayrı ölçülür.

Kullanım:  python src/prepare_detector_tr.py
Çıktı:     data/det_tr/  (data.yaml: GTSDB testi, data_rf.yaml: Roboflow testi)
"""
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from build_turkish_data import ETU, yolo_boxes
from classes import TURKISH_EXTRA, tr_codes
from make_turkish_synthetic import FLUO_FRAME_CODES, MAPPING, add_fluo_frame, load_sign

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GT = DATA / "gtsdb_1cls"
RF = DATA / "roboflow_tr"
OUT = DATA / "det_tr"
N_SYNTH = 1200
PSEUDO = json.loads((DATA / "isik_sozde_etiket.json").read_text(encoding="utf-8"))     if (DATA / "isik_sozde_etiket.json").exists() else {}
N_LIGHT = {"train": 1000, "val": 120, "test_isik": 200}
rng = np.random.default_rng(7)


def pseudo_lines(key):
    return [f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}"
            for x1, y1, x2, y2 in PSEUDO.get(key, [])]


def with_pseudo(kind, label_fn=None):
    """Etiket dosyasına o görüntünün otomatik ışık etiketlerini ekler."""
    def fn(text, stem):
        base = label_fn(text) if label_fn else text
        return "\n".join([l for l in base.splitlines() if l.strip()] + pseudo_lines(f"{kind}/{stem}"))
    return fn


def link(src, dst):
    """Disk alanı için aynı sürücüde sabit bağlantı (hard link), olmazsa kopya."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def add_split(img_dir, lbl_dir, split, prefix, label_fn=None):
    n = 0
    for img in sorted(Path(img_dir).iterdir()):
        lbl = Path(lbl_dir) / f"{img.stem}.txt"
        link(img, OUT / "images" / split / f"{prefix}{img.name}")
        text = lbl.read_text() if lbl.exists() else ""
        (OUT / "labels" / split / f"{prefix}{img.stem}.txt").write_text(label_fn(text, img.stem) if label_fn else text)
        n += 1
    return n


def rf_labels(names):
    def fn(text):
        out = []
        for line in text.splitlines():
            p = line.split()
            if p:                       # trafik ışıkları da artık bulunacak nesne
                out.append("0 " + " ".join(p[1:5]))
        return "\n".join(out)
    return fn


def etu_labels(text):
    out = []
    for _, x1, y1, x2, y2 in yolo_boxes(text):
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if x2 > x1 and y2 > y1:
            out.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return "\n".join(out)


def paste(scene, sign_rgba, box_size):
    """Levha çizimini sahneye yapıştırır; (x1, y1, x2, y2) veya None döndürür."""
    H, W = scene.shape[:2]
    h0, w0 = sign_rgba.shape[:2]
    s = box_size / max(h0, w0)
    sign = cv2.resize(sign_rgba, (max(4, int(w0 * s)), max(4, int(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = sign.shape[:2]
    # Küçük perspektif + döndürme
    pad = int(max(h, w) * 0.3)
    canvas = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
    canvas[pad:pad + h, pad:pad + w] = sign
    S = canvas.shape[1], canvas.shape[0]
    src = np.float32([[pad, pad], [pad + w, pad], [pad + w, pad + h], [pad, pad + h]])
    dst = src + rng.uniform(-0.07, 0.07, (4, 2)).astype(np.float32) * max(h, w)
    M = cv2.getPerspectiveTransform(src, dst)
    R = np.vstack([cv2.getRotationMatrix2D((S[0] / 2, S[1] / 2), rng.uniform(-8, 8), 1.0), [0, 0, 1]])
    canvas = cv2.warpPerspective(canvas, R @ M, S, flags=cv2.INTER_LINEAR)
    ys, xs = np.where(canvas[..., 3] > 40)
    if len(xs) == 0:
        return None
    canvas = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = canvas.shape[:2]
    if w >= W or h >= H * 0.62:
        return None
    x, y = int(rng.integers(0, W - w)), int(rng.integers(0, int(H * 0.62) - h))
    a = canvas[..., 3:4].astype(np.float32) / 255
    rgb = canvas[..., :3].astype(np.float32)[..., ::-1]           # RGBA(RGB) -> BGR
    # Sahnenin ışığına uydur: parlaklık/kontrast, hafif renk kayması, bulanıklık
    region = scene[y:y + h, x:x + w].astype(np.float32)
    gain = np.clip(region.mean() / 128, 0.35, 1.15) * rng.uniform(0.8, 1.1)
    rgb = rgb * gain * rng.uniform(0.92, 1.08, 3) + rng.uniform(-15, 15)
    out = rgb * a + region * (1 - a)
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    scene[y:y + h, x:x + w] = np.clip(out, 0, 255).astype(np.uint8)
    return x, y, x + w, y + h


def light_crops(split):
    """Roboflow ışık kesitleri (kasa dahil, dikey) -> RGBA listesi. Sarı için ortada yanan üretilmiş örnekler."""
    import build_turkish_data as btd
    items = [(c, img) for c, img in btd.roboflow_crops(split) if c in (163, 164, 165)]
    crops = [img for c, img in items if img.shape[0] >= 24 and img.shape[0] >= 1.5 * img.shape[1]]
    if split == "train":
        crops += [img for _, img in btd.yellow_from_red(items, 60)]
    return [np.dstack([c, np.full(c.shape[:2], 255, np.uint8)]) for c in crops]


def light_scenes(split, bases, base_lbl, crops, n, prefix):
    """Sahnelerin üst kısmına küçük trafik ışıkları yapıştırır (gruplar halinde, aynı yükseklikte)."""
    for i in range(n):
        base = bases[i % len(bases)]
        scene = cv2.imread(str(base))
        H, W = scene.shape[:2]
        boxes = []
        lbl = base_lbl / f"{base.stem}.txt"
        for line in (lbl.read_text().splitlines() if lbl.exists() else []):
            _, xc, yc, bw, bh = map(float, line.split()[:5])
            boxes.append(((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H))
        boxes += [(x1 * W, y1 * H, x2 * W, y2 * H) for x1, y1, x2, y2 in PSEUDO.get(f"gtsdb/{base.stem}", [])]
        new = []
        for _ in range(int(rng.integers(1, 3))):          # 1-2 grup
            size = float(np.exp(rng.uniform(np.log(14), np.log(70))))     # ışığın yüksekliği (px)
            crop = crops[rng.integers(len(crops))]
            for _try in range(10):
                tmp = scene.copy()
                b = paste(tmp, crop, size)
                if b and b[3] < H * 0.5 and all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]
                                                 for o in boxes + new):
                    scene = tmp
                    new.append(b)
                    # aynı direkte yan yana 0-2 ışık daha (aynı renk, aynı boy)
                    for _k in range(int(rng.integers(0, 3))):
                        gap = int((b[2] - b[0]) * rng.uniform(2, 6))
                        x0 = new[-1][2] + gap
                        if x0 + (b[2] - b[0]) >= W:
                            break
                        tmp = scene.copy()
                        b2 = paste_at(tmp, crop, size, x0, b[1])
                        if b2 and all(b2[2] < o[0] or b2[0] > o[2] or b2[3] < o[1] or b2[1] > o[3] for o in boxes + new):
                            scene = tmp
                            new.append(b2)
                    break
        cv2.imwrite(str(OUT / "images" / split / f"{prefix}{i:05d}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines = [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                 for x1, y1, x2, y2 in boxes + new]
        (OUT / "labels" / split / f"{prefix}{i:05d}.txt").write_text("\n".join(lines))
    return n


def paste_at(scene, sign_rgba, box_size, x, y):
    """paste() ile aynı, ama verilen konuma (döndürme/perspektif yok) - aynı direkteki ikinci ışık."""
    H, W = scene.shape[:2]
    h0, w0 = sign_rgba.shape[:2]
    s = box_size / max(h0, w0)
    sign = cv2.resize(sign_rgba, (max(4, int(w0 * s)), max(4, int(h0 * s))), interpolation=cv2.INTER_AREA)
    h, w = sign.shape[:2]
    x, y = int(x), int(y)
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return None
    a = sign[..., 3:4].astype(np.float32) / 255
    rgb = sign[..., :3].astype(np.float32)[..., ::-1]
    region = scene[y:y + h, x:x + w].astype(np.float32)
    rgb = rgb * np.clip(region.mean() / 128, 0.35, 1.15)
    scene[y:y + h, x:x + w] = np.clip(rgb * a + region * (1 - a), 0, 255).astype(np.uint8)
    return x, y, x + w, y + h


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test", "test_rf", "test_etu", "test_isik"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    names = yaml.safe_load((RF / "data.yaml").read_text(encoding="utf-8"))["names"]
    counts = {
        "gtsdb_train": add_split(GT / "images/train", GT / "labels/train", "train", "gtsdb_", with_pseudo("gtsdb")),
        "gtsdb_val": add_split(GT / "images/val", GT / "labels/val", "val", "gtsdb_", with_pseudo("gtsdb")),
        "gtsdb_test": add_split(GT / "images/test", GT / "labels/test", "test", "gtsdb_", with_pseudo("gtsdb")),
        "rf_train": add_split(RF / "train/images", RF / "train/labels", "train", "rf_", lambda t, _s, f=rf_labels(names): f(t)),
        "rf_val": add_split(RF / "valid/images", RF / "valid/labels", "val", "rf_", lambda t, _s, f=rf_labels(names): f(t)),
        "rf_test": add_split(RF / "test/images", RF / "test/labels", "test_rf", "rf_", lambda t, _s, f=rf_labels(names): f(t)),
    }
    if ETU.exists():
        counts.update({
            "etu_train": add_split(ETU / "train/images", ETU / "train/labels", "train", "etu_", with_pseudo("etu", etu_labels)),
            "etu_val": add_split(ETU / "valid/images", ETU / "valid/labels", "val", "etu_", with_pseudo("etu", etu_labels)),
            "etu_test": add_split(ETU / "test/images", ETU / "test/labels", "test_etu", "etu_", with_pseudo("etu", etu_labels)),
        })
    # Yapıştırılacak çizimler: Türk karşılığı olan bilinen sınıflar + tüm Türk ek sınıfları
    codes = sorted({c for c, _ in MAPPING.values()} | {c for _, code, _ in TURKISH_EXTRA for c in tr_codes(code)})
    signs = {c: load_sign(c) for c in codes}
    bases = sorted((GT / "images/train").glob("*.jpg"))
    for i in range(N_SYNTH):
        base = bases[i % len(bases)]
        scene = cv2.imread(str(base))
        H, W = scene.shape[:2]
        boxes = []
        for line in (GT / "labels/train" / f"{base.stem}.txt").read_text().splitlines():
            _, xc, yc, bw, bh = map(float, line.split())
            boxes.append(((xc - bw / 2) * W, (yc - bh / 2) * H, (xc + bw / 2) * W, (yc + bh / 2) * H))
        boxes += [(x1 * W, y1 * H, x2 * W, y2 * H) for x1, y1, x2, y2 in PSEUDO.get(f"gtsdb/{base.stem}", [])]
        new = []
        for _ in range(int(rng.integers(1, 5))):
            c = codes[rng.integers(len(codes))]
            sign = add_fluo_frame(signs[c], rng) if c in FLUO_FRAME_CODES and rng.random() < 0.5 else signs[c]
            size = float(np.exp(rng.uniform(np.log(18), np.log(110))))
            for _try in range(10):
                tmp = scene.copy()
                b = paste(tmp, sign, size)
                if b and all(b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3] for o in boxes + new):
                    scene = tmp
                    new.append(b)
                    break
        cv2.imwrite(str(OUT / "images/train" / f"syn_{i:05d}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, 90])
        lines = [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                 for x1, y1, x2, y2 in boxes + new]
        (OUT / "labels/train" / f"syn_{i:05d}.txt").write_text("\n".join(lines))
    counts["sentetik"] = N_SYNTH
    # Küçük trafik ışıkları: eğitim/doğrulama sahneleri GTSDB eğitim/doğrulama, test sahneleri GTSDB testi
    for split, src_split, rf_split in (("train", "train", "train"), ("val", "val", "valid"),
                                       ("test_isik", "test", "test")):
        crops = light_crops(rf_split)
        bases = sorted((GT / "images" / src_split).glob("*.jpg"))
        counts[f"isik_{split}"] = light_scenes(split, bases, GT / "labels" / src_split, crops,
                                                N_LIGHT[split], "isik_")
    for fname, test in (("data.yaml", "images/test"), ("data_rf.yaml", "images/test_rf"),
                        ("data_etu.yaml", "images/test_etu"), ("data_isik.yaml", "images/test_isik")):
        (OUT / fname).write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n"
                                 f"test: {test}\nnames:\n  0: \"levha\"\n", encoding="utf-8")
    print(counts)
    print(f"{len(codes)} farklı çizim yapıştırıldı -> {OUT}")


if __name__ == "__main__":
    main()
