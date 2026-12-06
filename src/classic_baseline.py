"""Klasik görüntü işleme karşılaştırma yöntemi: HOG + HSV renk histogramı + doğrusal SVM.

Derin öğrenme öncesi yaklaşım: öznitelikler elle tasarlanır, sınıflandırıcı öğrenilir.
  - HOG (Histogram of Oriented Gradients): levhanın şeklini ve içindeki sembolü kenar
    yönleriyle özetler.
  - HSV renk histogramı: kırmızı/mavi/sarı gibi renk bilgisini taşır.

Ayrıca HSV renk eşiklemesiyle levha maskesi çıkarma örneği üretir (renk_maskesi.png).

Kullanım:  python src/classic_baseline.py
"""
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from skimage.feature import hog
from tqdm import tqdm

from classes import CLASS_NAMES, NUM_CLASSES
from preprocess import load_cache

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "classification" / "hog_svm"


def features(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 8x8 hücre, 2x2 hücrelik blok (16x16), 9 yön aralığı -> 5x5 blok x 4 hücre x 9 = 900 boyut
    hog_f = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", feature_vector=True)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h = cv2.calcHist([hsv], [0], None, [18], [0, 180]).ravel()
    s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    color = np.concatenate([h, s]) / (48 * 48)              # 26 boyut
    return np.concatenate([hog_f, color * 4]).astype(np.float32)


def extract(X, desc):
    return np.stack([features(x) for x in tqdm(X, desc=desc)])


# --------------------------------------------------------------------------- #
# HSV renk eşiklemesi (klasik levha bulma yöntemi)
# --------------------------------------------------------------------------- #
def red_mask(rgb):
    """Kırmızı, HSV'de hue ekseninin iki ucunda yer alır (0-10 ve 160-180)."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
    m2 = cv2.inRange(hsv, (160, 70, 50), (180, 255, 255))
    return cv2.morphologyEx(m1 | m2, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def blue_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (100, 120, 40), (130, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def plot_color_masks(X, y, out):
    examples = [14, 1, 18, 13, 35, 38]   # dur, hız 30, dikkat, yol ver, ileri, sağdan
    fig, axes = plt.subplots(3, len(examples), figsize=(11, 5.6))
    for j, c in enumerate(examples):
        i = np.where(y == c)[0][len(np.where(y == c)[0]) // 2]
        img = cv2.resize(X[i], (96, 96))
        axes[0, j].imshow(img)
        axes[0, j].set_title(CLASS_NAMES[c], fontsize=8)
        axes[1, j].imshow(red_mask(img), cmap="gray")
        axes[2, j].imshow(blue_mask(img), cmap="gray")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Orijinal")
    axes[1, 0].set_ylabel("Kırmızı maske")
    axes[2, 0].set_ylabel("Mavi maske")
    fig.suptitle("HSV renk uzayında eşikleme ile levha bölgesi çıkarma", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_cache(48, use_clahe=True)
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    Xte, yte = data["test"]

    plot_color_masks(Xte, yte, OUT / "renk_maskesi.png")

    t0 = time.time()
    Ftr = extract(Xtr, "HOG eğitim")
    Fva = extract(Xva, "HOG doğrulama")
    Fte = extract(Xte, "HOG test")
    feat_time = time.time() - t0

    scaler = StandardScaler().fit(Ftr)
    Ftr, Fva, Fte = scaler.transform(Ftr), scaler.transform(Fva), scaler.transform(Fte)

    # C parametresini doğrulama setiyle seç
    best = (0, None, None)
    for C in (0.001, 0.01, 0.1):
        clf = LinearSVC(C=C, max_iter=5000, dual=False).fit(Ftr, ytr)
        va = (clf.predict(Fva) == yva).mean()
        print(f"C={C}: doğrulama %{va * 100:.2f}")
        if va > best[0]:
            best = (va, C, clf)
    val_acc, C, clf = best
    t1 = time.time()
    y_pred = clf.predict(Fte)
    pred_time = time.time() - t1

    metrics = {
        "model": "hog_svm", "clahe": True, "features": int(Ftr.shape[1]), "C": C,
        "val_acc": float(val_acc),
        "test_acc": float((y_pred == yte).mean()),
        "test_macro_f1": float(f1_score(yte, y_pred, average="macro")),
        "test_errors": int((y_pred != yte).sum()), "test_total": int(len(yte)),
        "feature_time_s": round(feat_time, 1),
        "inference_ms_per_image": round((feat_time / (len(Xtr) + len(Xva) + len(Xte))
                                         + pred_time / len(Xte)) * 1000, 3),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "sinif_raporu.txt").write_text(
        classification_report(yte, y_pred, labels=list(range(NUM_CLASSES)),
                              target_names=CLASS_NAMES[:NUM_CLASSES], digits=4), encoding="utf-8")
    np.save(OUT / "test_pred.npy", y_pred)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
