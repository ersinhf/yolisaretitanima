"""Tüm deney sonuçlarını toplayıp rapor tablolarını ve karşılaştırma grafiklerini üretir.

Kullanım:  python src/make_report_figures.py
Çıktılar:  outputs/rapor/tablolar.md, hata_orani.png, kategori_hata.png
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from classes import CATEGORIES
from preprocess import load_cache

ROOT = Path(__file__).resolve().parent.parent
CLS = ROOT / "outputs" / "classification"
OUT = ROOT / "outputs" / "rapor"

LABELS = {
    "hog_svm": "HOG + HSV + SVM (klasik)",
    "cnn": "CNN",
    "cnn_clahe": "CNN + CLAHE",
    "resnet18": "ResNet18",
    "resnet18_clahe": "ResNet18 + CLAHE",
}
SERIES = ["#257de0", "#f47230", "#00b894"]   # kategorik renkler, sabit sırayla
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_axisbelow(True)


def load_metrics():
    m = {}
    for k in LABELS:
        p = CLS / k / "metrics.json"
        if p.exists():
            m[k] = json.loads(p.read_text(encoding="utf-8"))
    return m


def classifier_table(m):
    rows = ["| Model | Giriş | Parametre | Doğrulama doğr. | Test doğr. | Makro F1 | Hatalı / 12630 | Eğitim süresi | Çıkarım (ms/görüntü) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for k, v in m.items():
        params = f"{v['params'] / 1e6:.2f} M" if "params" in v else f"{v['features']} öznitelik"
        size = f"{v.get('input_size', 48)} px"
        t = f"{v['train_time_s']:.0f} sn" if "train_time_s" in v else f"{v['feature_time_s']:.0f} sn*"
        ms = v.get("inference_ms_batch1", v.get("inference_ms_per_image"))
        rows.append(f"| {LABELS[k]} | {size} | {params} | %{v['val_acc'] * 100:.2f} | **%{v['test_acc'] * 100:.2f}** | "
                    f"{v['test_macro_f1']:.4f} | {v['test_errors']} | {t} | {ms:.2f} |")
    rows.append("\n\\* HOG için süre öznitelik çıkarma süresidir. CNN/ResNet çıkarım süresi GPU'da, batch=1, FP16.")
    return "\n".join(rows)


def seed_table():
    """Aynı ayarla farklı rastgele tohumlarla yapılan eğitimlerin ortalama ± standart sapması."""
    rows = ["| Model | Tekrar sayısı | Test doğruluğu (ort. ± std) | Hata sayısı (her tekrar) |",
            "|---|---|---|---|"]
    found = False
    stats = {}
    for k in ("cnn", "cnn_clahe", "resnet18", "resnet18_clahe"):
        runs = []
        for d in [CLS / k] + sorted(CLS.glob(f"{k}_s*")):
            p = d / "metrics.json"
            if p.exists():
                runs.append(json.loads(p.read_text(encoding="utf-8")))
        if len(runs) < 2:
            continue
        found = True
        acc = np.array([r["test_acc"] for r in runs]) * 100
        stats[k] = acc
        rows.append(f"| {LABELS[k]} | {len(runs)} | %{acc.mean():.2f} ± {acc.std(ddof=1):.2f} | "
                    f"{', '.join(str(r['test_errors']) for r in runs)} |")
    return ("\n".join(rows), stats) if found else (None, stats)


def plot_error_rates(m, seed_stats):
    """Test hata oranı. Tekrarı olan modellerde çubuk = ortalama, çizgi = en iyi-en kötü tekrar."""
    err = {}
    for k in m:
        if k in seed_stats:
            e = 100 - seed_stats[k]
            err[k] = (e.mean(), e.min(), e.max(), len(e))
        else:
            e = (1 - m[k]["test_acc"]) * 100
            err[k] = (e, e, e, 1)
    keys = sorted(err, key=lambda k: err[k][0])[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(keys) + 1.4))
    ys = range(len(keys))
    ax.barh(ys, [err[k][0] for k in keys], color=SERIES[0], height=0.6)
    for i, k in enumerate(keys):
        mean, lo, hi, n = err[k]
        if n > 1:
            ax.plot([lo, hi], [i, i], color=TEXT, lw=1.2)
            ax.plot([lo, lo], [i - 0.12, i + 0.12], color=TEXT, lw=1.2)
            ax.plot([hi, hi], [i - 0.12, i + 0.12], color=TEXT, lw=1.2)
        note = f"%{mean:.2f}" + (f"  ({n} tekrar: %{lo:.2f}-%{hi:.2f})" if n > 1 else "")
        ax.text(max(hi, mean) + 0.12, i, note, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([LABELS[k] for k in keys], color=TEXT)
    ax.set_xlabel("Test hata oranı (%), düşük daha iyi", color=TEXT)
    ax.set_xlim(0, max(v[2] for v in err.values()) * 1.45)
    ax.grid(axis="x", color=GRID)
    ax.set_title("GTSRB test setinde sınıflandırma hata oranı", loc="left", fontweight="bold", color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "hata_orani.png", dpi=130)
    plt.close(fig)


def plot_category_errors(m):
    # Her model ailesinden doğrulama başarısı en yüksek olan ayar
    keys = [k for k in ("hog_svm", "cnn_clahe", "resnet18") if k in m]
    if not keys:
        return None
    y = load_cache(48, True)["test"][1]
    cats = list(CATEGORIES)
    table = {}
    for k in keys:
        pred = np.load(CLS / k / "test_pred.npy")
        table[k] = [float((pred[np.isin(y, CATEGORIES[c])] != y[np.isin(y, CATEGORIES[c])]).mean() * 100)
                    for c in cats]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        xs = np.arange(len(cats)) + (j - (len(keys) - 1) / 2) * w
        ax.bar(xs, table[k], width=w * 0.92, color=SERIES[j], label=LABELS[k])
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, color=TEXT)
    ax.set_ylabel("Test hata oranı (%)", color=TEXT)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Levha kategorisine göre hata oranı", loc="left", fontweight="bold", color=TEXT)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "kategori_hata.png", dpi=130)
    plt.close(fig)
    rows = ["| Kategori | " + " | ".join(LABELS[k] for k in keys) + " |",
            "|---|" + "---|" * len(keys)]
    for i, c in enumerate(cats):
        rows.append(f"| {c} | " + " | ".join(f"%{table[k][i]:.2f}" for k in keys) + " |")
    return "\n".join(rows)


def detection_table():
    rows = ["| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|---|"]
    found = False
    for v in ("1cls", "43cls"):
        p = ROOT / "outputs" / "detection" / f"yolo_{v}.json"
        if p.exists():
            found = True
            d = json.loads(p.read_text(encoding="utf-8"))
            label = "YOLOv8s tek sınıf (levha var/yok)" if v == "1cls" else "YOLOv8s 43 sınıf"
            rows.append(f"| {label} | {d['test_precision']:.3f} | {d['test_recall']:.3f} | "
                        f"**{d['test_mAP50']:.3f}** | {d['test_mAP50_95']:.3f} |")
    return "\n".join(rows) if found else None


def pipeline_table():
    p = ROOT / "outputs" / "pipeline" / "karsilastirma.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    rows = ["| Sistem | mAP@0.5 | Precision | Recall | F1 | Doğru / gerçek levha | ms/görüntü |",
            "|---|---|---|---|---|---|---|"]
    for k, v in d.items():
        ms = f"{v['ms_goruntu']:.1f}" if "ms_goruntu" in v else "-"
        if k.startswith("YOLOv8 + "):
            k = "YOLOv8 + " + LABELS.get(k[len("YOLOv8 + "):], k)
        rows.append(f"| {k} | **{v['mAP50']:.3f}** | {v['precision@0.5']:.3f} | {v['recall@0.5']:.3f} | "
                    f"{v['f1@0.5']:.3f} | {v['dogru']} / {v['gt_levha']} | {ms} |")
    rows.append("\nPrecision, recall ve F1 toplam güven ≥ 0.5 eşiğinde, IoU ≥ 0.5 ve doğru sınıf şartıyla hesaplanmıştır.")
    return "\n".join(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = load_metrics()
    parts = ["# Rapor tabloları (otomatik üretildi)\n", "## Sınıflandırma (GTSRB test, 12630 görüntü)\n",
             classifier_table(m)]
    seeds, seed_stats = seed_table()
    plot_error_rates(m, seed_stats)
    if seeds:
        parts += ["\n## Tekrarlanabilirlik (farklı rastgele tohumlar)\n", seeds]
    cat = plot_category_errors(m)
    if cat:
        parts += ["\n## Kategoriye göre hata oranı\n", cat]
    det = detection_table()
    if det:
        parts += ["\n## Tespit (GTSDB test, 300 görüntü)\n", det]
    pipe = pipeline_table()
    if pipe:
        parts += ["\n## Uçtan uca sistem (GTSDB test, 300 görüntü)\n", pipe]
    (OUT / "tablolar.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\n".join(parts))


if __name__ == "__main__":
    main()
