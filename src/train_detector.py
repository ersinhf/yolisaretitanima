"""YOLOv8 levha tespit modelini GTSDB üzerinde eğitir ve test eder.

Kullanım:
  python src/train_detector.py --variant 1cls            # iki aşamalı sistem için
  python src/train_detector.py --variant 43cls           # tek aşamalı karşılaştırma

Çıktılar:
  runs/detect/yolo_<variant>/        - ultralytics eğitim çıktıları (eğriler, örnekler)
  models/yolo_<variant>.pt           - en iyi ağırlıklar
  outputs/detection/yolo_<variant>.json
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["1cls", "43cls"], default="1cls")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data", default=None, help="veri seti yaml (varsayılan: data/gtsdb_<variant>/data.yaml)")
    ap.add_argument("--name", default=None, help="model adı (varsayılan: yolo_<variant>)")
    ap.add_argument("--extra-test", nargs="*", default=[], help="ayrıca test edilecek yaml'lar (ör. Roboflow, ETÜ)")
    args = ap.parse_args()

    data_yaml = Path(args.data) if args.data else ROOT / "data" / f"gtsdb_{args.variant}" / "data.yaml"
    if not data_yaml.is_absolute():
        data_yaml = ROOT / data_yaml
    # Proje başka bir klasöre taşınmış olabilir: veri yolunu güncel konuma göre yeniden yaz
    lines = data_yaml.read_text(encoding="utf-8").splitlines()
    lines = [f"path: {data_yaml.parent.as_posix()}" if l.startswith("path:") else l for l in lines]
    data_yaml.write_text("\n".join(lines), encoding="utf-8")
    name = args.name or f"yolo_{args.variant}"
    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,          # levhalar küçük (medyan ~35 px), yüksek çözünürlük şart
        batch=args.batch,
        project=str(ROOT / "runs" / "detect"),
        name=name,
        exist_ok=True,
        fliplr=0.0,                # yatay çevirme yön levhalarını bozar
        degrees=3.0,
        scale=0.5,
        mosaic=1.0,
        close_mosaic=15,
        patience=40,
        workers=4,
        seed=42,
        plots=True,
    )

    best = ROOT / "runs" / "detect" / name / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / f"{name}.pt")

    # Hiç görülmemiş 300 test görüntüsünde değerlendirme
    m = YOLO(str(best))
    r = m.val(data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch,
              project=str(ROOT / "runs" / "detect"), name=f"{name}_test", exist_ok=True)
    metrics = {
        "variant": args.variant, "weights": args.weights, "imgsz": args.imgsz,
        "test_precision": float(r.box.mp), "test_recall": float(r.box.mr),
        "test_mAP50": float(r.box.map50), "test_mAP50_95": float(r.box.map),
        "speed_ms": {k: round(v, 2) for k, v in r.speed.items()},
    }
    for i, extra in enumerate(args.extra_test):
        r2 = m.val(data=str(ROOT / extra), split="test", imgsz=args.imgsz, batch=args.batch,
                   project=str(ROOT / "runs" / "detect"), name=f"{name}_test{i + 2}", exist_ok=True)
        metrics["ek_test" if i == 0 else f"ek_test{i + 1}"] = {
            "veri": extra, "precision": float(r2.box.mp), "recall": float(r2.box.mr),
            "mAP50": float(r2.box.map50), "mAP50_95": float(r2.box.map)}
    out = ROOT / "outputs" / "detection"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
