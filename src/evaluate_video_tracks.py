"""Elle etiketlenmiş video izleri üzerinde sınıflandırıcıları karşılaştırır.

Her model, izlerin AYNI kesitlerini sınıflandırır; iz sınıfı olasılıkların toplamıyla (oylama)
belirlenir. Böylece yalnızca sınıflandırıcının etkisi ölçülür. Uygulamadaki gibi en az 3 karede
görülmeyen izler gösterilmez.

Kullanım:  python src/evaluate_video_tracks.py data/video_madencilik/istanbul_b etiketler_test.json
Çıktı:     <klasör>/karsilastirma.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from classes import CLASS_NAMES, NUM_CLASSES, REJECT_CLASS, TR_FIRST, UNKNOWN_CLASS
from pipeline import TrafficSignRecognizer
from tracking import confident, decide

ROOT = Path(__file__).resolve().parent.parent
MIN_FRAMES = 3
MODELS = ["resnet18", "resnet18_ret", "resnet18_ret_tr"]
for _a in sys.argv:
    if _a.startswith("--modeller="):          # ör. --modeller=resnet18_ret_tr_etuoncesi,resnet18_ret_tr
        MODELS = _a.split("=", 1)[1].split(",")
COLOR = "--renk-yok" not in sys.argv          # kırmızı çerçeve kontrolü (karşılaştırma için kapatılabilir)


def main():
    d = Path(sys.argv[1])
    if not d.is_absolute():
        d = ROOT / d
    labels = json.loads((d / sys.argv[2]).read_text(encoding="utf-8"))
    tracks = json.loads((d / "izler.json").read_text(encoding="utf-8"))["izler"]
    truth = {int(t): ("levha_degil", None) for t in labels["levha_degil"]}
    sub = labels.get("taninmayan_tur", {})
    truth.update({int(t): ("taninmayan", sub.get(str(t))) for t in labels["taninmayan"]})
    truth.update({int(t): ("levha", c) for t, c in labels["levha"].items()})

    crops = {t: [cv2.cvtColor(cv2.imread(str(d / "kesitler" / k)), cv2.COLOR_BGR2RGB)
                 for k in tracks[str(t)]["kesitler"]] for t in truth}
    results = {}
    for name in MODELS:
        if not (ROOT / "models" / f"{name}.pt").exists():
            continue
        rec = TrafficSignRecognizer(classifier=name)
        r = {"yanlis_tespit_gosterilen": 0, "yanlis_tespit_toplam": 0,
             "levha_dogru": 0, "levha_reddedilen": 0, "levha_taninmayan_dendi": 0, "levha_toplam": 0,
             "taninmayan_dogru": 0, "taninmayan_bilinen_sinif_dendi": 0, "taninmayan_reddedilen": 0,
             "taninmayan_toplam": 0, "turk_levha_toplam": 0, "turk_levha_dogru_ad": 0,
             "turk_levha_taninmayan_dendi": 0, "turk_levha_yanlis_ad": 0, "hatalar": []}
        for t, (kind, cls) in truth.items():
            shown_len = tracks[str(t)]["kare_sayisi"] >= MIN_FRAMES
            pr = rec.classify_probs(crops[t])
            if COLOR:
                pr = rec.apply_color_check(pr, crops[t])               # video modu: "levha değil" oyu
            vote, vconf = decide(pr.sum(0))    # uygulamayla aynı karar kuralı
            if not confident(vote, vconf):    # sınıfa özel güven eşiği (DUR): gösterilmez
                vote = REJECT_CLASS
            shown = shown_len and vote != REJECT_CLASS
            if kind == "levha_degil":
                r["yanlis_tespit_toplam"] += 1
                r["yanlis_tespit_gosterilen"] += shown
                if shown:
                    r["hatalar"].append((t, "levha_degil", CLASS_NAMES[vote]))
            elif kind == "taninmayan":
                if not shown_len:
                    continue
                r["taninmayan_toplam"] += 1
                r["taninmayan_reddedilen"] += vote == REJECT_CLASS
                r["taninmayan_bilinen_sinif_dendi"] += vote < NUM_CLASSES
                # "doğru": adı biliniyorsa doğru Türk sınıfı ya da en azından "Tanınmayan" demek
                r["taninmayan_dogru"] += vote == UNKNOWN_CLASS or (cls is not None and vote == cls)
                if cls is not None:
                    r["turk_levha_toplam"] += 1
                    r["turk_levha_dogru_ad"] += vote == cls
                    r["turk_levha_taninmayan_dendi"] += vote == UNKNOWN_CLASS
                    r["turk_levha_yanlis_ad"] += vote not in (cls, UNKNOWN_CLASS, REJECT_CLASS)
                    if vote != cls:
                        r["hatalar"].append((t, CLASS_NAMES[cls], CLASS_NAMES[vote]))
            elif cls is not None:
                if not shown_len:
                    continue
                r["levha_toplam"] += 1
                r["levha_dogru"] += vote == cls
                r["levha_reddedilen"] += vote == REJECT_CLASS
                r["levha_taninmayan_dendi"] += vote == UNKNOWN_CLASS
                if vote != cls:
                    r["hatalar"].append((t, CLASS_NAMES[cls], CLASS_NAMES[vote]))
        results[name] = r
        print(f"{name:15s} yanlış tespit gösterilen {r['yanlis_tespit_gosterilen']}/{r['yanlis_tespit_toplam']}  "
              f"levha doğru {r['levha_dogru']}/{r['levha_toplam']} (reddedilen {r['levha_reddedilen']})  "
              f"tanınmayan doğru {r['taninmayan_dogru']}/{r['taninmayan_toplam']} "
              f"(bilinen sınıf dendi {r['taninmayan_bilinen_sinif_dendi']})  "
              f"Türk levhası doğru adla {r['turk_levha_dogru_ad']}/{r['turk_levha_toplam']}")
    (d / "karsilastirma.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
