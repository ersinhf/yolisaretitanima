"""Bir sürüş videosundaki tüm levha adaylarını takip ederek toplar (sert negatif madenciliği).

YOLO + ByteTrack ile her fiziksel nesneye bir iz kimliği verilir. Her iz için birkaç kesit
kaydedilir ve gözle etiketlemek için özet sayfaları üretilir. Etiketler (levha / levha değil)
daha sonra label_tracks.json dosyasına yazılır ve train_classifier.py --reject ile kullanılır.

Kullanım:
  python src/mine_video_tracks.py VIDEO --start 0 --end 270 --step 2 --out data/video_madencilik/istanbul_a
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from classes import CLASS_NAMES  # noqa: E402
from pipeline import TrafficSignRecognizer  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--step", type=int, default=2, help="her N karede bir işle")
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-track", type=int, default=8, help="iz başına saklanacak en fazla kesit")
    args = ap.parse_args()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    (out / "kesitler").mkdir(parents=True, exist_ok=True)

    rec = TrafficSignRecognizer(classifier="resnet18")
    det = rec.detector
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f0, f1 = int(args.start * fps), min(n, int(args.end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tracks = {}
    for k in range(f0, f1):
        ok, frame = cap.read()
        if not ok:
            break
        if (k - f0) % args.step:
            continue
        r = det.track(frame, imgsz=1280, conf=args.conf, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        if r.boxes.id is None:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        crops, metas = [], []
        for (x1, y1, x2, y2), c, tid in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.id.int().tolist()):
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if x2 - x1 < 6 or y2 - y1 < 6:
                continue
            crops.append(rgb[y1:y2, x1:x2])
            metas.append((tid, c, (x1, y1, x2, y2)))
        for (tid, c, box), crop, (cls, cc) in zip(metas, crops, rec.classify_crops(crops)):
            t = tracks.setdefault(tid, {"kareler": [], "kesitler": []})
            t["kareler"].append({"kare": k, "sn": round(k / fps, 2), "tespit": round(c, 3),
                                 "sinif": cls, "sinif_guven": round(cc, 3), "kutu": box})
            if len(t["kesitler"]) < args.per_track or len(t["kareler"]) % 4 == 0:
                p = out / "kesitler" / f"{tid:05d}_{k:06d}.png"
                cv2.imwrite(str(p), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                t["kesitler"].append(p.name)
        if (k - f0) % (args.step * 600) == 0:
            print(f"  {k / fps:6.1f} sn, {len(tracks)} iz")
    cap.release()

    # Özet: her iz için çoğunluk oyu ve en güvenilir kesit
    summary = {}
    for tid, t in tracks.items():
        votes = np.zeros(len(CLASS_NAMES))
        for fr in t["kareler"]:
            votes[fr["sinif"]] += fr["sinif_guven"] * fr["tespit"]
        best = max(t["kareler"], key=lambda f: f["tespit"])
        summary[tid] = {"kare_sayisi": len(t["kareler"]), "ilk_sn": t["kareler"][0]["sn"],
                        "son_sn": t["kareler"][-1]["sn"], "oy_sinif": int(votes.argmax()),
                        "en_iyi_tespit": best["tespit"],
                        "boyut_px": int(np.median([f["kutu"][2] - f["kutu"][0] for f in t["kareler"]])),
                        "kesitler": t["kesitler"]}
    (out / "izler.json").write_text(json.dumps({"video": args.video, "fps": fps, "baslangic": args.start,
                                                "bitis": args.end, "izler": summary, "detay": tracks},
                                               ensure_ascii=False), encoding="utf-8")
    contact_sheets(out, summary)
    print(f"{len(summary)} iz, {sum(len(t['kesitler']) for t in summary.values())} kesit -> {out}")


def contact_sheets(out, summary, per_page=48):
    """Gözle etiketleme için: her iz için en büyük kesit + iz no + model tahmini."""
    ids = sorted(summary, key=lambda i: summary[i]["ilk_sn"])
    for p in range(0, len(ids), per_page):
        page = ids[p:p + per_page]
        cols = 8
        rows = -(-len(page) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
        for ax in np.atleast_1d(axes).flat:
            ax.axis("off")
        for ax, tid in zip(np.atleast_1d(axes).flat, page):
            s = summary[tid]
            imgs = [cv2.imread(str(out / "kesitler" / k)) for k in s["kesitler"]]
            img = max(imgs, key=lambda im: im.shape[0] * im.shape[1])
            ax.imshow(cv2.cvtColor(cv2.resize(img, (96, 96)), cv2.COLOR_BGR2RGB))
            ax.set_title(f"#{tid} {s['ilk_sn']:.0f}s {s['kare_sayisi']}k\n{CLASS_NAMES[s['oy_sinif']][:16]}", fontsize=6.5)
        fig.tight_layout()
        fig.savefig(out / f"ozet_{p // per_page + 1:02d}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
