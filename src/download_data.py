"""GTSRB veri setini indirir (torchvision üzerinden, resmi kaynaktan).

Kullanım:  python src/download_data.py
Sonuç:     data/gtsrb/ altında eğitim (~26 bin) ve test (~12.6 bin) görüntüleri
"""
from pathlib import Path

from torchvision.datasets import GTSRB

ROOT = Path(__file__).resolve().parent.parent / "data"


def main():
    ROOT.mkdir(exist_ok=True)
    for split in ("train", "test"):
        ds = GTSRB(root=str(ROOT), split=split, download=True)
        print(f"{split:5s}: {len(ds):6d} görüntü")


if __name__ == "__main__":
    main()
