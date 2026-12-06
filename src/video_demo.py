"""Video dosyası veya webcam üzerinde gerçek zamanlı levha tanıma.

Kullanım:
  python src/video_demo.py --source 0                    # webcam
  python src/video_demo.py --source yol.mp4 --out sonuc.mp4
Çıkmak için pencere açıkken 'q' tuşuna basın.
"""
import argparse
import time

import cv2

from pipeline import TrafficSignRecognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="video yolu veya kamera numarası")
    ap.add_argument("--out", default=None, help="işlenmiş videoyu kaydet (.mp4)")
    ap.add_argument("--classifier", default="resnet18")
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.source}")
    rec = TrafficSignRecognizer(classifier=args.classifier)
    writer = None
    fps_avg = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        dets = [d for d in rec(frame) if d.score >= args.min_score]
        out = rec.draw(frame, dets)
        fps = 1 / (time.perf_counter() - t)
        fps_avg = fps if fps_avg == 0 else 0.9 * fps_avg + 0.1 * fps
        cv2.putText(out, f"FPS: {fps_avg:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if args.out:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (w, h))
            writer.write(out)
        if not args.no_window:
            cv2.imshow("Yol Isareti Tanima", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"Ortalama FPS: {fps_avg:.1f}")


if __name__ == "__main__":
    main()
