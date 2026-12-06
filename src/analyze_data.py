"""GTSRB keşifsel veri analizi (EDA).

Kullanım:  python src/analyze_data.py
Çıktılar:  outputs/eda/ altında grafikler ve ozet.txt

Üretilenler:
  1_sinif_dagilimi.png   - sınıf başına eğitim görüntüsü sayısı (dengesizlik)
  2_ornekler.png         - her sınıftan bir örnek
  3_boyutlar.png         - görüntü genişlik/yükseklik dağılımı
  4_parlaklik.png        - ortalama parlaklık dağılımı
  5_on_isleme.png        - karanlık görüntülerde histogram eşitleme ve CLAHE
  6_clahe_parametre.png  - CLAHE kırpma sınırı karşılaştırması
  ozet.txt               - sayısal özet
"""
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import GTSRB
from tqdm import tqdm

from classes import CATEGORIES, CLASS_NAMES, NUM_CLASSES
from preprocess import apply_clahe

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "eda"

# Grafik stili: tek seri -> tek renk, ızgara geri planda
BAR = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "grid.color": GRID,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
})


def load_split(split):
    ds = GTSRB(root=str(ROOT / "data"), split=split, download=False)
    return [(Path(p), int(y)) for p, y in ds._samples]


def read_rgb(path):
    img = cv2.imread(str(path))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def equalize_hist(rgb):
    """Klasik histogram eşitleme: yalnızca parlaklık (Y) kanalına uygulanır."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def plot_class_distribution(counts):
    order = sorted(range(NUM_CLASSES), key=lambda c: counts[c])
    fig, ax = plt.subplots(figsize=(9, 11))
    vals = [counts[c] for c in order]
    ax.barh(range(NUM_CLASSES), vals, color=BAR, height=0.7)
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels([f"{c:2d} · {CLASS_NAMES[c]}" for c in order], fontsize=8, color=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Eğitim görüntüsü sayısı")
    ax.set_title("Sınıf başına eğitim görüntüsü sayısı", color=TEXT)
    # Yalnızca en az ve en çok örnekli sınıfları etiketle
    for i in (0, NUM_CLASSES - 1):
        ax.text(vals[i] + 20, i, str(vals[i]), va="center", fontsize=8, color=TEXT)
    ax.set_ylim(-0.6, NUM_CLASSES - 0.4)
    fig.tight_layout()
    fig.savefig(OUT / "1_sinif_dagilimi.png")
    plt.close(fig)


def plot_samples(train):
    first = {}
    for p, y in train:
        # Her sınıfın bir dizisinin ortasından bir kare al (ilk kareler çok küçük/uzak)
        if y not in first and p.stem.endswith("_00015"):
            first[y] = p
    fig, axes = plt.subplots(5, 9, figsize=(13, 8.5))
    for ax in axes.flat:
        ax.axis("off")
    for c in range(NUM_CLASSES):
        ax = axes.flat[c]
        ax.imshow(cv2.resize(read_rgb(first[c]), (64, 64)))
        name = CLASS_NAMES[c]
        if len(name) > 18:
            name = name[:17] + "…"
        ax.set_title(f"{c}: {name}", fontsize=7, color=TEXT)
    fig.suptitle("Her sınıftan bir örnek", x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "2_ornekler.png")
    plt.close(fig)


def plot_sizes(widths, heights):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, data, label in ((axes[0], widths, "Genişlik (piksel)"), (axes[1], heights, "Yükseklik (piksel)")):
        ax.hist(data, bins=40, color=BAR, edgecolor="white", linewidth=0.5)
        ax.axvline(np.median(data), color=TEXT, linewidth=1, linestyle="--")
        ax.text(np.median(data), ax.get_ylim()[1] * 0.95, f"  medyan {np.median(data):.0f}",
                fontsize=8, color=TEXT, va="top")
        ax.set_xlabel(label)
    axes[0].set_ylabel("Görüntü sayısı")
    axes[0].set_title("Görüntü boyutları (eğitim seti)", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "3_boyutlar.png")
    plt.close(fig)


def plot_brightness(brightness, dark_thr):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(brightness, bins=50, color=BAR, edgecolor="white", linewidth=0.5)
    ax.axvline(dark_thr, color=TEXT, linewidth=1, linestyle="--")
    share = (np.array(brightness) < dark_thr).mean() * 100
    ax.text(dark_thr, ax.get_ylim()[1] * 0.95, f"  < {dark_thr}: görüntülerin %{share:.1f}'i çok karanlık",
            fontsize=8, color=TEXT, va="top")
    ax.set_xlabel("Ortalama parlaklık (0-255)")
    ax.set_ylabel("Görüntü sayısı")
    ax.set_title("Görüntü parlaklığı dağılımı", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "4_parlaklik.png")
    plt.close(fig)
    return share


def plot_preprocessing(dark_paths):
    rows = len(dark_paths)
    fig, axes = plt.subplots(rows, 3, figsize=(6.5, 2.2 * rows))
    titles = ["Orijinal", "Histogram eşitleme", "CLAHE (clip 8)"]
    for r, p in enumerate(dark_paths):
        img = cv2.resize(read_rgb(p), (48, 48), interpolation=cv2.INTER_AREA)
        for c, out in enumerate((img, equalize_hist(img), apply_clahe(img))):
            ax = axes[r, c]
            ax.imshow(out)
            ax.axis("off")
            if r == 0:
                ax.set_title(titles[c], fontsize=10, color=TEXT)
    fig.suptitle("Karanlık görüntülerde kontrast iyileştirme", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "5_on_isleme.png")
    plt.close(fig)


def plot_clahe_params(dark_paths, bright_paths):
    """CLAHE kırpma sınırının (clip) etkisi: karanlık ve parlak görüntülerde."""
    paths = dark_paths[:3] + bright_paths[:2]
    clips = [None, 2, 4, 8, 16]
    fig, axes = plt.subplots(len(paths), len(clips), figsize=(2 * len(clips), 2 * len(paths)))
    for r, p in enumerate(paths):
        img = cv2.resize(read_rgb(p), (48, 48), interpolation=cv2.INTER_AREA)
        for c, clip in enumerate(clips):
            ax = axes[r, c]
            ax.imshow(img if clip is None else apply_clahe(img, clip=clip))
            ax.axis("off")
            if r == 0:
                ax.set_title("Orijinal" if clip is None else f"clip = {clip}", fontsize=10, color=TEXT)
    fig.suptitle("CLAHE kırpma sınırının etkisi (4x4 bölge, 48 px)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT / "6_clahe_parametre.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    test = load_split("test")

    train_counts = Counter(y for _, y in train)
    test_counts = Counter(y for _, y in test)
    # Eğitim görüntüleri 30 karelik "iz"ler (aynı levhanın ardışık kareleri) halinde gelir.
    tracks = {(y, p.stem.split("_")[0]) for p, y in train}

    widths, heights, brightness = [], [], []
    for p, _ in tqdm(train, desc="Görüntüler okunuyor"):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        widths.append(w)
        heights.append(h)
        brightness.append(float(img.mean()))

    dark_thr = 40
    order = np.argsort(brightness)
    # Farklı sınıflardan en karanlık 4 örnek
    dark_paths, seen = [], set()
    for i in order:
        p, y = train[i]
        if y not in seen and brightness[i] > 8:  # tamamen siyah olanları atla
            dark_paths.append(p)
            seen.add(y)
        if len(dark_paths) == 4:
            break

    plot_class_distribution(train_counts)
    plot_samples(train)
    plot_sizes(widths, heights)
    dark_share = plot_brightness(brightness, dark_thr)
    plot_preprocessing(dark_paths)
    bright_paths = [train[i][0] for i in order[::-1][::4000][:2]]
    plot_clahe_params(dark_paths, bright_paths)

    mn = min(train_counts, key=train_counts.get)
    mx = max(train_counts, key=train_counts.get)
    cat_lines = [
        f"  {cat:16s}: {sum(train_counts[c] for c in ids):6d} görüntü, {len(ids)} sınıf"
        for cat, ids in CATEGORIES.items()
    ]
    summary = "\n".join([
        "GTSRB VERİ SETİ ÖZETİ",
        "=" * 40,
        f"Sınıf sayısı          : {NUM_CLASSES}",
        f"Eğitim görüntüsü      : {len(train)}",
        f"Test görüntüsü        : {len(test)}",
        f"Eğitimdeki iz sayısı  : {len(tracks)} (iz başına ~{len(train) / len(tracks):.0f} kare)",
        "",
        f"En az örnekli sınıf   : {mn} - {CLASS_NAMES[mn]} ({train_counts[mn]})",
        f"En çok örnekli sınıf  : {mx} - {CLASS_NAMES[mx]} ({train_counts[mx]})",
        f"Dengesizlik oranı     : {train_counts[mx] / train_counts[mn]:.1f}x",
        "",
        f"Genişlik  min/medyan/maks : {min(widths)} / {np.median(widths):.0f} / {max(widths)}",
        f"Yükseklik min/medyan/maks : {min(heights)} / {np.median(heights):.0f} / {max(heights)}",
        f"Ortalama parlaklık        : {np.mean(brightness):.1f} (0-255)",
        f"Çok karanlık (<{dark_thr})       : %{dark_share:.1f}",
        "",
        "Kategorilere göre eğitim görüntüsü:",
        *cat_lines,
        "",
        "Test seti sınıf dağılımı eğitimle aynı oranda mı?",
        f"  Korelasyon: {np.corrcoef([train_counts[c] for c in range(NUM_CLASSES)], [test_counts[c] for c in range(NUM_CLASSES)])[0, 1]:.3f}",
    ])
    (OUT / "ozet.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nGrafikler: {OUT}")


if __name__ == "__main__":
    main()
