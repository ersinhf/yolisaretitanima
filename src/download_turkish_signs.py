"""Wikimedia Commons'tan Türkiye trafik levhası çizimlerini (250 px PNG önizleme) indirir.

Kaynak: Commons "SVG ... road signs of Turkey" kategorileri. Dosyaların bir kısmı kamu malı
(public domain), bir kısmı CC BY-SA 4.0 lisanslıdır. Her dosyanın lisansı, yazarı ve Commons
sayfası data/turkiye_wikimedia/kaynaklar.json içine kaydedilir (atıf için).

Kullanım:  python src/download_turkish_signs.py
Çıktı:     data/turkiye_wikimedia/raw/*.png, kaynaklar.json, onizleme.png
"""
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "turkiye_wikimedia"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "yol-isareti-tanima-student-project/1.0 (educational)"}
CATEGORIES = [
    "Category:SVG mandatory road signs of Turkey",
    "Category:SVG priority road signs of Turkey",
    "Category:SVG prohibitory road signs of Turkey",
    "Category:SVG warning road signs of Turkey",
    "Category:SVG information road signs of Turkey",
]


def fetch(url, tries=6):
    """429 (çok fazla istek) gelirse Retry-After kadar bekleyip yeniden dener."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * (k + 1)
            print(f"  429, {wait} sn bekleniyor")
            time.sleep(wait)


def api(params):
    q = urllib.parse.urlencode({**params, "format": "json"})
    return json.loads(fetch(f"{API}?{q}"))


def main():
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    files = []
    for cat in CATEGORIES:
        d = api({"action": "query", "list": "categorymembers", "cmtitle": cat,
                 "cmtype": "file", "cmlimit": 500})
        files += [m["title"] for m in d["query"]["categorymembers"]]
    print(f"{len(files)} dosya bulundu")

    meta = {}
    for i in range(0, len(files), 40):
        d = api({"action": "query", "titles": "|".join(files[i:i + 40]), "prop": "imageinfo",
                 "iiprop": "url|extmetadata", "iiurlwidth": 250})
        for page in d["query"]["pages"].values():
            ii = page["imageinfo"][0]
            em = ii.get("extmetadata", {})
            meta[page["title"]] = {
                "thumb": ii["thumburl"], "sayfa": ii["descriptionurl"],
                "lisans": em.get("LicenseShortName", {}).get("value", "?"),
                "yazar": re.sub(r"<[^>]+>", "", em.get("Artist", {}).get("value", "?")).strip(),
            }

    total = 0
    for title, m in meta.items():
        name = title[5:].rsplit(".", 1)[0].replace(" ", "_") + ".png"
        p = raw / name
        m["dosya"] = name
        if not p.exists():
            p.write_bytes(fetch(m["thumb"]))
            time.sleep(1.0)  # Commons'a nazik davran (hız sınırı)
        total += p.stat().st_size
    (OUT / "kaynaklar.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    lic = sorted({m["lisans"] for m in meta.values()})
    print(f"{len(meta)} görüntü indirildi, toplam {total / 1e6:.1f} MB. Lisanslar: {lic}")

    # Eşleştirme için önizleme sayfası
    names = sorted(m["dosya"] for m in meta.values())
    cols = 12
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, n in zip(axes.flat, names):
        img = cv2.imread(str(raw / n), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        if img.ndim == 3 and img.shape[2] == 4:  # saydam arka planı beyaza
            a = img[..., 3:4] / 255.0
            img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(n.replace("Turkey_road_sign_", "").replace("TR_road_sign_", "").replace(".png", ""),
                     fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "onizleme.png", dpi=80)


if __name__ == "__main__":
    main()
