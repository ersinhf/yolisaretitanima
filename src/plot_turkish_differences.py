"""En çok hata yapılan Türk levhalarını Almanya'daki (GTSRB) karşılıklarıyla yan yana gösterir.

Kullanım:  python src/plot_turkish_differences.py   (evaluate_turkish.py sentetik deneyinden sonra)
Çıktı:     outputs/turkiye_sentetik/farklar.png
"""
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from classes import CLASS_NAMES
from make_turkish_synthetic import MAPPING, load_sign
from preprocess import load_cache

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "turkiye_sentetik"


def main():
    res = json.loads((RES / "sonuclar.json").read_text(encoding="utf-8"))
    acc = {int(k): v for k, v in res["modeller"]["resnet18"]["sinif_bazinda"].items()}
    worst = sorted(acc, key=acc.get)[:7]
    worst.append(14)   # karşılaştırma için: tasarımı farklı ama %100 tanınan "DUR"

    X, y = load_cache(112, False)["test"]
    fig, axes = plt.subplots(3, len(worst), figsize=(2.0 * len(worst), 6.6))
    for j, c in enumerate(worst):
        code, group = MAPPING[c]
        sign = load_sign(code)
        a = sign[..., 3:4] / 255
        axes[0, j].imshow((sign[..., :3] * a + 255 * (1 - a)).astype(np.uint8))
        axes[0, j].set_title(f"{CLASS_NAMES[c]}\n%{acc[c] * 100:.0f} doğru", fontsize=8)
        syn = sorted((ROOT / "data" / "turkiye_sentetik" / "test" / str(c)).glob("*.png"))[3]
        axes[1, j].imshow(cv2.cvtColor(cv2.imread(str(syn)), cv2.COLOR_BGR2RGB))
        # GTSRB'den en parlak/kontrastlı örneği seç (tasarımı en net gösteren)
        idx = np.where(y == c)[0]
        best = idx[np.argmax([X[i].std() for i in idx])]
        axes[2, j].imshow(X[best])
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Türkiye\n(çizim)", fontsize=9)
    axes[1, 0].set_ylabel("Türkiye\n(sentetik)", fontsize=9)
    axes[2, 0].set_ylabel("Almanya\n(GTSRB)", fontsize=9)
    fig.suptitle("En zor Türk levhaları ve Almanya'daki karşılıkları (son sütun: karşılaştırma için DUR)",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "farklar.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
