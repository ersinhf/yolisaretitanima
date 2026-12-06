"""Reddetme sınıfları için eğitim verisi üretir: "Levha değil" (43) ve "Tanınmayan levha" (44).

Kaynaklar
  Levha değil:
    1. GTSDB eğitim sahnelerinden levha içermeyen rastgele kesitler (kolay negatifler)
    2. YOLO'nun GTSDB eğitim görüntülerindeki yanlış tespitleri (sert negatifler)
    3. Sürüş videolarından elle "levha_degil" etiketlenmiş izler (data/video_madencilik/*/etiketler.json)
    4. Uygulamada "Yanlış tespit" olarak işaretlenen kesitler (data/yanlis_tespitler/)
  Tanınmayan levha:
    1. GTSRB'de karşılığı olmayan Türk levhası çizimlerinden sentetik görüntüler
    2. Videolardan "taninmayan" etiketlenmiş izler

Eğitim/doğrulama bölümü kaynak grubuna göre yapılır (aynı iz, aynı çizim, aynı sahne
görüntüsü iki tarafa düşmez).

Kullanım:  python src/build_reject_data.py
Çıktı:     data/cache/reject_{48,112}{,_clahe}.npz
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from classes import REJECT_CLASS, TURKISH_EXTRA, UNKNOWN_CLASS, tr_codes
from make_turkish_synthetic import MAPPING, RAW, background_pool, load_sign, render
from preprocess import prepare_crop

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GTSDB = DATA / "gtsdb_1cls"
W, H = 1360, 800
rng = np.random.default_rng(0)

# "Tanınmayan" için kullanılmayacak çizimler: araç arkasındaki "OKUL TAŞITI" panolarıyla
# karışan şerit/ok panoları (onları "Levha değil" olarak etiketledik) ve eşleştirilmiş sınıflar.
EXCLUDE_PREFIX = ("T-28", "T-29a", "T-30", "T-31", "T-32", "T-33", "T-34", "T-35")


def gtsdb_boxes(split):
    out = {}
    for lbl in (GTSDB / "labels" / split).glob("*.txt"):
        boxes = []
        for line in lbl.read_text().splitlines():
            _, xc, yc, w, h = map(float, line.split())
            boxes.append(((xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H))
        out[lbl.stem] = boxes
    return out


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def random_background_crops(boxes_by_img, n):
    """Levha kutularıyla örtüşmeyen, levha boyutunda (16-128 px) kare kesitler."""
    items = []
    names = sorted(boxes_by_img)
    while len(items) < n:
        name = names[rng.integers(len(names))]
        s = int(rng.integers(16, 129))
        x, y = int(rng.integers(0, W - s)), int(rng.integers(0, H - s))
        box = (x, y, x + s, y + s)
        if any(iou(box, b) > 0.0 for b in boxes_by_img[name]):
            continue
        items.append((f"gtsdb_{name}", name, box))
    return items


def yolo_false_positives(boxes_by_img):
    det = YOLO(str(ROOT / "models" / "yolo_1cls.pt"))
    items = []
    for name, gts in sorted(boxes_by_img.items()):
        r = det.predict(str(GTSDB / "images" / "train" / f"{name}.jpg"), imgsz=1280, conf=0.05, verbose=False)[0]
        for b in r.boxes.xyxy.tolist():
            if all(iou(b, g) < 0.2 for g in gts):
                items.append((f"gtsdb_{name}", name, tuple(int(v) for v in b)))
    return items


def crop_gtsdb(items):
    out, cache = [], {}
    for group, name, (x1, y1, x2, y2) in items:
        if name not in cache:
            cache.clear()
            cache[name] = cv2.cvtColor(cv2.imread(str(GTSDB / "images" / "train" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
        img = cache[name]
        c = img[max(0, y1):y2, max(0, x1):x2]
        if c.size and min(c.shape[:2]) >= 6:
            out.append((group, c))
    return out


def video_tracks(label, skip_subtyped=False):
    """Etiketlenmiş video izlerinin tüm kesitleri. label: 'levha_degil' veya 'taninmayan'.

    skip_subtyped: Türkiye ek sınıflarından birine alt etiketlenmiş tanınmayan izleri atla
    (60 sınıflı modelde bunlar kendi sınıflarına aittir, "Tanınmayan levha"ya değil).
    """
    out = []
    for lab_file in sorted((DATA / "video_madencilik").glob("*/etiketler.json")):
        d = lab_file.parent
        labels = json.loads(lab_file.read_text(encoding="utf-8"))
        tracks = json.loads((d / "izler.json").read_text(encoding="utf-8"))["izler"]
        sub = labels.get("taninmayan_tur", {})
        for tid in labels.get(label, []):
            if skip_subtyped and sub.get(str(tid)) is not None:
                continue
            for k in tracks[str(tid)]["kesitler"]:
                img = cv2.imread(str(d / "kesitler" / k))
                if img is not None:
                    out.append((f"{d.name}_{tid}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def feedback_crops():
    out = []
    for p in sorted((DATA / "yanlis_tespitler").rglob("*.png")):
        img = cv2.imread(str(p))
        if img is not None:
            out.append((f"geri_bildirim_{p.stem.split('_')[0]}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def unknown_synthetic(per_sign=30, exclude_tr=False):
    used = {code for code, _ in MAPPING.values()}
    if exclude_tr:   # Türkiye ek sınıflarının çizimleri artık kendi sınıflarında
        used |= {c for _, code, _ in TURKISH_EXTRA for c in tr_codes(code)}
    files = []
    for p in sorted(RAW.glob("*.png")):
        if not p.stem.startswith(("Turkey_road_sign_", "TR_road_sign_")):
            continue          # standart levha olmayan panolar (HGS, kavşak bilgi panosu vb.)
        code = p.stem.replace("Turkey_road_sign_", "").replace("TR_road_sign_", "")
        if code in used or code.startswith(EXCLUDE_PREFIX):
            continue
        files.append(code)
    bgs = background_pool(set(range(0, 600)), rng, 300)
    out = []
    for code in files:
        sign = load_sign(code)
        for _ in range(per_sign):
            out.append((f"cizim_{code}", render(sign, bgs[rng.integers(len(bgs))], rng)))
    return out, files


def known_turkish():
    """Bilinen 40 sınıfın Türk tasarımlı sentetik görüntüleri (make_turkish_synthetic.py 'egitim' seti).

    Bunlar olmadan model "Türk tasarımı = tanınmayan levha" kısayolunu öğreniyor: tanınmayan
    örneklerin hepsi Türk çizimlerinden, bilinen sınıfların hepsi Alman fotoğraflarından geliyor.
    """
    out = {}
    d = DATA / "turkiye_sentetik" / "egitim"
    for cls_dir in sorted(d.iterdir()) if d.exists() else []:
        for p in sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(p))
            out.setdefault(int(cls_dir.name), []).append((f"trsen_{p.stem}", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def split_by_group(items, val_ratio=0.15):
    groups = sorted({g for g, _ in items})
    rng.shuffle(groups)
    val_groups = set(groups[:max(1, int(len(groups) * val_ratio))])
    tr = [img for g, img in items if g not in val_groups]
    va = [img for g, img in items if g in val_groups]
    return tr, va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tr", action="store_true", help="60 sınıflı (_tr) model için: Türkiye ek sınıflarını 'Tanınmayan'dan çıkar")
    args = ap.parse_args()
    boxes = gtsdb_boxes("train")
    neg = crop_gtsdb(random_background_crops(boxes, 3000))
    fps = crop_gtsdb(yolo_false_positives(boxes))
    vid_neg = video_tracks("levha_degil")
    fb = feedback_crops()
    unk_syn, unk_codes = unknown_synthetic(exclude_tr=args.tr)
    vid_unk = video_tracks("taninmayan", skip_subtyped=args.tr)
    print(f"Levha değil: rastgele {len(neg)}, YOLO yanlış tespit {len(fps)}, video {len(vid_neg)}, geri bildirim {len(fb)}")
    print(f"Tanınmayan: sentetik {len(unk_syn)} ({len(unk_codes)} çizim), video {len(vid_unk)}")

    # Az sayıdaki gerçek (video) örnekler eğitimde daha sık görülsün diye çoğaltılır
    neg_items = neg + fps + vid_neg * 4 + fb * 4
    unk_items = unk_syn + vid_unk * 4
    parts = {}
    known = known_turkish()
    print(f"Bilinen sınıfların Türk sentetik örnekleri: {sum(len(v) for v in known.values())} ({len(known)} sınıf)")
    for cls, items in [(REJECT_CLASS, neg_items), (UNKNOWN_CLASS, unk_items)] + sorted(known.items()):
        tr, va = split_by_group(items)
        parts[cls] = (tr, va)
        if cls >= REJECT_CLASS:
            print(f"  sınıf {cls}: eğitim {len(tr)}, doğrulama {len(va)}")

    (DATA / "cache").mkdir(exist_ok=True)
    for size in (48, 112):
        for clahe in (False, True):
            arr = {}
            for split, idx in (("train", 0), ("val", 1)):
                X, y = [], []
                for cls, pr in parts.items():
                    X += [prepare_crop(img, size, clahe) for img in pr[idx]]
                    y += [cls] * len(pr[idx])
                arr[f"X_{split}"] = np.stack(X).astype(np.uint8)
                arr[f"y_{split}"] = np.array(y, dtype=np.int64)
            out = DATA / "cache" / f"reject{'_tr' if args.tr else ''}_{size}{'_clahe' if clahe else ''}.npz"
            np.savez(out, **arr)
    meta = {"levha_degil": {"rastgele": len(neg), "yolo_yanlis": len(fps), "video": len(vid_neg), "geri_bildirim": len(fb)},
            "taninmayan": {"sentetik": len(unk_syn), "cizim_sayisi": len(unk_codes), "video": len(vid_unk)},
            "bilinen_turk_sentetik": sum(len(v) for v in known.values()),
            "cizimler": unk_codes}
    (DATA / "cache" / f"reject{'_tr' if args.tr else ''}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Hazır:", DATA / "cache")


if __name__ == "__main__":
    main()
