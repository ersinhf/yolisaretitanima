"""Türk levhası çizimlerinden sentetik test görüntüleri üretir.

Her resmi çizim (Wikimedia Commons), gerçek yol sahnelerinden (GTSDB) kesilmiş arka planlara
yerleştirilir ve gerçek kamera koşullarını taklit eden rastgele bozulmalar uygulanır:
perspektif, döndürme, ölçek, parlaklık/kontrast, bulanıklık, gürültü, düşük çözünürlük, JPEG.

İki ayrı küme üretilir (arka planlar farklı görüntülerden alınır, sızıntı olmaz):
  data/turkiye_sentetik/test/<sınıf>/   - ölçüm için
  data/turkiye_sentetik/egitim/<sınıf>/ - ince ayar deneyi için

Kullanım:  python src/make_turkish_synthetic.py      (önce download_turkish_signs.py)
"""
import json
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from classes import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "turkiye_wikimedia" / "raw"
OUT = ROOT / "data" / "turkiye_sentetik"
BG_DIR = ROOT / "data" / "gtsdb_1cls" / "images" / "train"
BG_LBL = ROOT / "data" / "gtsdb_1cls" / "labels" / "train"

# GTSRB sınıfı -> (Türk levhası kodu, tasarım farkı)
# "aynı": Almanya'daki levhayla şekil, renk ve sembol olarak aynı/çok benzer
# "yazı": aynı tasarım, farklı rakam yazı tipi
# "farklı": belirgin tasarım farkı (açıklama yanında)
MAPPING = {
    1: ("TT-29-30", "yazı"), 2: ("TT-29-50", "yazı"), 3: ("TT-29-60", "yazı"),
    4: ("TT-29-70", "yazı"), 5: ("TT-29-80", "yazı"),
    6: ("TT-33-80", "farklı"),    # TR: siyah rakam + kalın siyah şerit; DE: gri, 5 ince çizgi
    9: ("TT-27", "aynı"), 10: ("TT-28", "aynı"),
    11: ("T-22a", "aynı"), 12: ("B-38", "aynı"), 13: ("TT-1", "aynı"),
    14: ("TT-2", "farklı"),       # TR: "DUR"; DE: "STOP"
    15: ("TT-5", "aynı"), 16: ("TT-10a", "aynı"), 17: ("TT-4", "aynı"), 18: ("T-20", "aynı"),
    19: ("T-1b", "aynı"), 20: ("T-1a", "aynı"),
    21: ("T-2b", "aynı"),         # ilk viraj sola, Almanya'daki ile aynı yön
    22: ("T-7", "aynı"), 23: ("T-8", "aynı"), 24: ("T-4b", "aynı"), 25: ("T-15", "aynı"),
    26: ("T-16", "aynı"), 27: ("T-11", "aynı"), 28: ("T-12", "aynı"), 29: ("T-13", "aynı"),
    30: ("T-37", "aynı"), 31: ("T-14b", "aynı"),
    32: ("TT-32", "farklı"),      # TR: tek kalın siyah şerit; DE: gri, 5 ince çizgi
    33: ("TT-35g", "aynı"), 34: ("TT-35h", "aynı"), 35: ("TT-35c", "aynı"),
    36: ("TT-35d", "aynı"), 37: ("TT-35e", "aynı"), 38: ("TT-36a", "aynı"),
    39: ("TT-36b", "aynı"), 40: ("TT-37", "aynı"),
    41: ("TT-34a", "farklı"),     # TR: beyaz zemin + kalın şerit; DE: gri, 5 ince çizgi
    42: ("TT-34b", "farklı"),
}


# Okul bölgelerinde yaya/okul geçidi bilgi levhaları fosforlu sarı-yeşil çerçeveyle kullanılır
FLUO_FRAME_CODES = {"B-14a", "B-14b"}


def add_fluo_frame(rgba, rng):
    """Levhanın etrafına fosforlu sarı-yeşil çerçeve ekler (RGBA)."""
    import numpy as np
    h, w = rgba.shape[:2]
    pad = int(max(h, w) * rng.uniform(0.06, 0.12))
    out = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
    out[...] = (int(rng.uniform(190, 235)), 255, int(rng.uniform(0, 60)), 255)   # RGB sarı-yeşil
    a = rgba[..., 3:4] / 255.0
    inner = out[pad:pad + h, pad:pad + w]
    inner[..., :3] = (rgba[..., :3] * a + inner[..., :3] * (1 - a)).astype(np.uint8)
    return out


def load_sign(code):
    path = next(p for p in (RAW / f"Turkey_road_sign_{code}.png", RAW / f"TR_road_sign_{code}.png")
                if p.exists())
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def background_pool(indices, rng, n):
    """GTSDB sahnelerinden, levha içermeyen rastgele kareler keser."""
    files = sorted(BG_DIR.glob("*.jpg"))
    files = [f for f in files if int(f.stem) in indices]
    out = []
    while len(out) < n:
        f = files[rng.integers(len(files))]
        img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        boxes = []
        for line in (BG_LBL / f"{f.stem}.txt").read_text().splitlines():
            _, xc, yc, bw, bh = map(float, line.split())
            boxes.append(((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
        s = int(rng.integers(40, 160))
        x, y = int(rng.integers(0, w - s)), int(rng.integers(0, h - s))
        if any(x < b[2] and x + s > b[0] and y < b[3] and y + s > b[1] for b in boxes):
            continue
        out.append(cv2.resize(img[y:y + s, x:x + s], (128, 128)))
    return out


def render(sign_rgba, bg, rng):
    """Levhayı arka plana yerleştirir ve kamera bozulmaları uygular. 128x128 RGB döner."""
    S = 128
    # Levha kadrajın ~%80-95'ini kaplar (GTSRB ROI kırpımlarına benzer)
    frac = rng.uniform(0.80, 0.95)
    size = int(S * frac)
    sign = cv2.resize(sign_rgba, (size, size), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((S, S, 4), np.uint8)
    off = (S - size) // 2
    canvas[off:off + size, off:off + size] = sign

    # Perspektif + döndürme + küçük kaydırma
    src = np.float32([[0, 0], [S, 0], [S, S], [0, S]])
    jit = rng.uniform(-0.08, 0.08, (4, 2)) * S
    dst = src + jit.astype(np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    R = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-10, 10), 1.0)
    M = np.vstack([R, [0, 0, 1]]) @ M
    canvas = cv2.warpPerspective(canvas, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))

    a = canvas[..., 3:4].astype(np.float32) / 255
    sign_rgb = canvas[..., :3].astype(np.float32)
    # Levha yüzeyi: parlaklık, kontrast ve renk sıcaklığı (güneş, gölge, akşam)
    sign_rgb = sign_rgb * rng.uniform(0.35, 1.1) + rng.uniform(-20, 20)
    sign_rgb *= rng.uniform(0.9, 1.1, 3)
    img = sign_rgb * a + bg.astype(np.float32) * (1 - a)
    # Genel aydınlatma (sahnenin tamamı karanlık/parlak olabilir)
    img = img * rng.uniform(0.4, 1.15)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Hareket veya odak bulanıklığı
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (k, k), 0)
        else:
            kern = np.zeros((k, k), np.float32)
            kern[k // 2, :] = 1 / k
            img = cv2.filter2D(img, -1, kern)
    # Düşük çözünürlük: levhanın uzaktan çekilmesi (GTSRB medyanı ~43 px)
    small = int(rng.integers(26, 64))
    img = cv2.resize(cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA), (S, S),
                     interpolation=cv2.INTER_LINEAR)
    # Sensör gürültüsü ve JPEG sıkıştırması
    img = np.clip(img + rng.normal(0, rng.uniform(1, 8), img.shape), 0, 255).astype(np.uint8)
    q = int(rng.integers(40, 95))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return cv2.resize(img, (small, small), interpolation=cv2.INTER_AREA)


def build(split, bg_indices, n_per_class, seed):
    rng = np.random.default_rng(seed)
    d = OUT / split
    if d.exists():
        shutil.rmtree(d)
    bgs = background_pool(bg_indices, rng, 400)
    for cls, (code, _) in MAPPING.items():
        sign = load_sign(code)
        (d / str(cls)).mkdir(parents=True)
        for i in range(n_per_class):
            img = render(sign, bgs[rng.integers(len(bgs))], rng)
            # render() RGB döndürür; diske BGR yazılır
            cv2.imwrite(str(d / str(cls) / f"{code}_{i:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def preview():
    test = OUT / "test"
    classes = sorted(MAPPING)
    rows = -(-len(classes) // 6)
    fig, axes = plt.subplots(rows, 12, figsize=(14, 1.27 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for j, cls in enumerate(classes):
        code = MAPPING[cls][0]
        r, c = divmod(j, 6)
        orig = load_sign(code)
        a = orig[..., 3:4] / 255
        orig = (orig[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        axes[r, c * 2].imshow(orig)
        axes[r, c * 2].set_title(f"{cls}: {CLASS_NAMES[cls][:16]}", fontsize=6.5)
        ex = sorted((test / str(cls)).glob("*.png"))[0]
        axes[r, c * 2 + 1].imshow(cv2.cvtColor(cv2.imread(str(ex)), cv2.COLOR_BGR2RGB))
        axes[r, c * 2 + 1].set_title(f"sentetik ({code})", fontsize=6.5)
    fig.suptitle("Türk levhası çizimleri ve üretilen sentetik test örnekleri", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    out = ROOT / "outputs" / "turkiye_sentetik"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "onizleme.png", dpi=110)
    plt.close("all")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Test ve eğitim için arka planlar farklı GTSDB görüntülerinden alınır
    build("test", set(range(0, 300)), n_per_class=40, seed=1)
    build("egitim", set(range(300, 600)), n_per_class=40, seed=2)
    (OUT / "eslestirme.json").write_text(json.dumps(
        {str(k): {"kod": v[0], "tasarim": v[1], "sinif": CLASS_NAMES[k]} for k, v in MAPPING.items()},
        indent=1, ensure_ascii=False), encoding="utf-8")
    preview()
    n = sum(1 for _ in (OUT / "test").rglob("*.png"))
    print(f"{len(MAPPING)} sınıf, test {n} görüntü, eğitim {n} görüntü -> {OUT}")


if __name__ == "__main__":
    main()
