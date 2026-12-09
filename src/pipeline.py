"""Uçtan uca yol işareti tanıma: YOLOv8 (nerede?) + CNN/ResNet (hangi levha?).

Kullanım (kod içinden):
    from pipeline import TrafficSignRecognizer
    rec = TrafficSignRecognizer(classifier="resnet18")
    results = rec(image_bgr)
    annotated = rec.draw(image_bgr, results)

Komut satırından tek görüntü:
    python src/pipeline.py resim.jpg --out sonuc.jpg
"""
import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from classes import CATEGORIES, CLASS_NAMES, REJECT_CLASS, UNKNOWN_CLASS
from models import INPUT_SIZE, load_classifier
from preprocess import prepare_crop

ROOT = Path(__file__).resolve().parent.parent
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

# Kutu rengi levha kategorisine göre (kimlik etiketle de yazılır, yalnızca renge dayanmaz)
CATEGORY_COLORS = {
    "Hız sınırı": (37, 125, 224),
    "Yasaklama": (236, 70, 71),
    "Yasak sonu": (102, 102, 102),
    "Tehlike uyarısı": (242, 166, 0),
    "Mecburi yön": (106, 76, 226),
    "Öncelik": (0, 138, 23),
    "Tanınmayan": (55, 55, 55),
    "Bilgi": (0, 120, 180),
    "Yönlendirme": (190, 150, 0),
    "Trafik ışığı": (20, 20, 20),
}
CLASS_TO_CATEGORY = {c: cat for cat, ids in CATEGORIES.items() for c in ids}
LIGHT_COLORS = dict(zip(CATEGORIES["Trafik ışığı"], [(220, 30, 30), (210, 150, 0), (0, 160, 60)]))
CLASS_TO_CATEGORY[REJECT_CLASS] = "Tanınmayan"  # yalnızca keep_rejected ile görünür
LIGHT_CLASSES = CATEGORIES["Trafik ışığı"]          # kırmızı, sarı, yeşil (yukarıdan aşağı lamba sırası)
LIGHT_RULE_MIN_H = 60      # lamba kuralı yalnızca yakın (büyük) ışıklarda
LIGHT_RULE_MARGIN = 0.2    # en parlak lamba ikinciden en az bu oranda parlak olmalı
TRACK_LOW_CONF = 0.1      # videoda var olan izi sürdürmek için en düşük tespit güveni (ByteTrack)
_LAMP_HUE = (lambda H: (H <= 15) | (H >= 160),       # üst lamba kırmızı
             lambda H: (H >= 12) & (H <= 35),         # orta lamba sarı
             lambda H: (H >= 45) & (H <= 100))        # alt lamba yeşil


def lit_lamp(crop_rgb):
    """Dikey ışık kasasında hangi lambanın yandığı: (0 kırmızı / 1 sarı / 2 yeşil, pay) ya da (None, 0).

    Kasa üçe bölünür; her bölmede kendi renginde ve doygun piksellerin (parlaklık x doygunluk)
    üst %10'u puanlanır. Mutlak eşik yerine lambalar kıyaslanır: yakından bakınca sönük lambanın
    renkli camı da güneşte parlar, ama yanan lamba belirgin şekilde daha parlak ve doygundur.
    Kenarlara giren arka plan (kırmızı çatı, gökyüzü) karışmasın diye yalnızca orta şerit kullanılır.
    Işık kasası koyu olmalı ve yanan renk tek bölmede toplanmalı: kırmızı direk gibi baştan sona
    aynı renkte olan nesneler böylece elenir."""
    h, w = crop_rgb.shape[:2]
    if h < 1.6 * w:
        return None, 0.0
    t = h // 3
    hsv = cv2.cvtColor(np.ascontiguousarray(crop_rgb[:3 * t, int(w * 0.2):int(round(w * 0.8))]),
                       cv2.COLOR_RGB2HSV).astype(np.float32)
    if np.median(hsv[..., 2]) > 110:           # kasa koyu değil
        return None, 0.0
    s = np.zeros(3)
    frac = np.zeros((3, 3))                    # frac[bölme, renk]: o renkteki doygun piksel oranı
    for k in range(3):
        sec = hsv[k * t:(k + 1) * t].reshape(-1, 3)
        for j in range(3):
            frac[k, j] = (_LAMP_HUE[j](sec[:, 0]) & (sec[:, 1] >= 80)).mean()
        m = _LAMP_HUE[k](sec[:, 0]) & (sec[:, 1] >= 80)
        if frac[k, k] >= 0.02:
            s[k] = np.percentile(sec[m, 2] * sec[m, 1] / 255, 90)
    i = int(s.argmax())
    second = np.sort(s)[-2]
    if s[i] < 60 or max(frac[k, i] for k in range(3) if k != i) > 0.6 * frac[i, i]:
        return None, 0.0
    return i, float((s[i] - second) / s[i])


def _font(size):
    for f in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


@dataclass
class Detection:
    box: tuple            # x1, y1, x2, y2 (piksel)
    det_conf: float       # YOLO'nun "burada levha var" güveni
    class_id: int
    cls_conf: float       # sınıflandırıcının güveni
    name: str
    track_id: int = None  # video takibinde iz numarası
    probs: np.ndarray = None  # tüm sınıf olasılıkları (iz oylaması için)

    @property
    def score(self):
        return self.det_conf * self.cls_conf


class TrafficSignRecognizer:
    def __init__(self, detector=None, classifier="resnet18",
                 det_conf=0.25, imgsz=1280, pad=0.0, similarity=False, color_check=True, light_rule=True):
        # Varsayılan tespit modeli: Türk sahneleri ve TTLR trafik ışıklarıyla eğitilmiş yolo_1cls_tr_ttlr2
        # (TTLR'nin bozuk etiketli light_* görüntüleri çıkarılmış); yoksa sırayla eski modeller
        if detector is None:
            detector = next(d for d in ("yolo_1cls_tr_ttlr2", "yolo_1cls_tr_ttlr", "yolo_1cls_tr", "yolo_1cls")
                            if (ROOT / "models" / f"{d}.pt").exists() or d == "yolo_1cls")
        self.detector_name = detector
        self.detector = YOLO(str(ROOT / "models" / f"{detector}.pt"))
        self.model_name = classifier.split("_")[0]
        self.use_clahe = "clahe" in classifier
        self.size = INPUT_SIZE[self.model_name]
        self.classifier = load_classifier(classifier, ROOT / "models", DEV)
        # Son doğrusal katmanın girdisi = öznitelik vektörü ("parmak izi")
        self._feat = {}
        last = [m for m in self.classifier.modules() if isinstance(m, torch.nn.Linear)][-1]
        last.register_forward_hook(lambda m, i, o: self._feat.__setitem__("f", i[0]))
        self.color_check = color_check
        self.light_rule = light_rule
        # Açık küme kontrolü için sınıf prototipleri (varsa)
        self.proto = None
        pf = ROOT / "models" / f"{classifier}_prototip.npz"
        if similarity and pf.exists():
            d = np.load(pf)
            self.proto = {"protos": d["protos"], "sinif_esik": d["sinif_esik"].copy(),
                          "genel_esik": float(d["genel_esik"]),
                          "sign_cls": np.array([c for c in np.where(d["has"])[0] if c != REJECT_CLASS])}
        self.classifier_outputs = self.classifier.fc.out_features if hasattr(self.classifier, "fc")             else self.classifier.classifier[-1].out_features
        self.det_conf = det_conf
        self.imgsz = imgsz
        self.pad = pad
        self.timing = {}

    @property
    def has_reject(self):
        return self.classifier_outputs > REJECT_CLASS

    @torch.no_grad()
    def classify_features(self, crops_rgb):
        """(olasılıklar (N, C), L2 normlu öznitelik vektörleri (N, D)) döndürür."""
        if not crops_rgb:
            return np.zeros((0, self.classifier_outputs), np.float32), np.zeros((0, 1), np.float32)
        x = np.stack([prepare_crop(c, self.size, self.use_clahe) for c in crops_rgb])
        x = torch.from_numpy(x).to(DEV).permute(0, 3, 1, 2).float().div(255)
        x = (x - MEAN) / STD
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            probs = self.classifier(x).float().softmax(1).cpu().numpy()
        f = torch.nn.functional.normalize(self._feat["f"].float(), dim=1).cpu().numpy()
        return probs, f

    def similarity_check(self, probs, feats):
        """Açık küme kontrolü (bkz. build_prototypes.py). Olasılıkları yerinde düzeltir.

        Hiçbir levha prototipine benzemeyen tespit -> "Levha değil"; levhaya benzeyip tahmin
        edilen sınıfa benzemeyen -> "Tanınmayan levha".
        """
        if self.proto is None or len(probs) == 0 or probs.shape[1] <= UNKNOWN_CLASS:
            return probs
        P = self.proto
        sims = feats @ P["protos"].T
        smax = sims[:, P["sign_cls"]].max(1)
        pred = probs.argmax(1)
        own = sims[np.arange(len(pred)), pred]
        for i, c in enumerate(pred):
            if c == REJECT_CLASS:
                continue
            if smax[i] < P["genel_esik"]:
                probs[i] = 0
                probs[i, REJECT_CLASS] = 1.0
            elif own[i] < P["sinif_esik"][c] and c != UNKNOWN_CLASS:
                probs[i] = 0
                probs[i, UNKNOWN_CLASS] = 1.0
        self.last_sims = (smax, own)
        return probs

    def apply_color_check(self, probs, crops_rgb, boxes=None, img_shape=None, target=REJECT_CLASS):
        """Kırmızı çerçeve kontrolü (bkz. color_check.py). Kırmızı çerçeveli bir sınıf tahmin edildiği
        halde çerçevede hiç kırmızı yoksa o tespitin olasılıkları `target` sınıfına aktarılır.
        Görüntü kenarına değen (kesik) levhalarda kontrol yapılmaz."""
        if not self.color_check or probs.shape[1] <= UNKNOWN_CLASS or len(probs) == 0:
            return probs
        from color_check import SHAPE, ring_coverage
        H, W = img_shape[:2] if img_shape is not None else (None, None)
        for i, c in enumerate(probs.argmax(1)):
            shape = SHAPE.get(int(c))
            if shape is None:
                continue
            if boxes is not None and H is not None:
                x1, y1, x2, y2 = boxes[i]
                if x1 <= 3 or y1 <= 3 or x2 >= W - 3 or y2 >= H - 3:
                    continue
            if ring_coverage(crops_rgb[i], shape) == 0:
                probs[i] = 0
                probs[i, target] = 1.0
        return probs

    def classify_probs(self, crops_rgb):
        """Kırpılmış levhaların tüm sınıf olasılıkları: (N, sınıf sayısı) numpy dizisi."""
        probs, feats = self.classify_features(crops_rgb)
        raw = probs.copy()
        return self.apply_light_rule(raw, self.similarity_check(probs, feats), crops_rgb)

    def apply_light_rule(self, raw, probs, crops_rgb):
        """Yakındaki trafik ışıklarında rengi yanan lambadan okur (bkz. lit_lamp).

        Sınıflandırıcı eğitimde az büyük ışık gördüğü için yakın ışıkta kararsızlaşır; o zaman benzerlik
        kontrolü ışığı "Levha değil" diye eler. Sınıflandırıcının ilk tahmini bir ışıksa ve lamba kuralı
        emin ise ret geri alınır ve renk kuraldan gelir. Kural emin değilse hiçbir şey değişmez."""
        if not self.light_rule or raw.shape[1] <= max(LIGHT_CLASSES):
            return probs
        for i, c in enumerate(raw.argmax(1)):
            if c not in LIGHT_CLASSES or crops_rgb[i].shape[0] < LIGHT_RULE_MIN_H:
                continue
            lamp, margin = lit_lamp(crops_rgb[i])
            if lamp is None or margin < LIGHT_RULE_MARGIN:
                continue
            probs[i] = 0
            probs[i, LIGHT_CLASSES[lamp]] = max(0.9, float(raw[i].max()))
        return probs

    def classify_crops(self, crops_rgb):
        """Kırpılmış levhaları toplu olarak sınıflandırır -> (sınıf, güven) listesi."""
        p = self.classify_probs(crops_rgb)
        return list(zip(p.argmax(1).tolist(), p.max(1).tolist()))

    def reset_tracker(self):
        """Videoda atlama yapıldığında ByteTrack durumunu sıfırlar."""
        pred = getattr(self.detector, "predictor", None)
        for t in getattr(pred, "trackers", []) or []:
            t.reset()

    def __call__(self, image_bgr, track=False, keep_rejected=False):
        """track=True: ByteTrack ile iz numarası verir (video). Varsayılan: tek görüntü.

        Reddetme sınıflı modellerde "Levha değil" tespitleri atılır (keep_rejected=False).
        Takip modunda atılmaz: karar, izin tüm karelerinin oylamasıyla verilir.
        """
        t0 = time.perf_counter()
        if track:
            # ByteTrack'in ikinci aşaması: eşiğin altındaki (>= TRACK_LOW_CONF) kutular yeni iz başlatmaz,
            # yalnızca var olan izi sürdürür. Uzaktaki ışığın güveni bir kare düşünce iz kopmasın.
            lo = min(self.det_conf, TRACK_LOW_CONF)
            for tk in getattr(getattr(self.detector, "predictor", None), "trackers", None) or []:
                tk.args.track_high_thresh = tk.args.new_track_thresh = self.det_conf
                tk.args.track_low_thresh = lo
            r = self.detector.track(image_bgr, imgsz=self.imgsz, conf=lo, persist=True,
                                    tracker="bytetrack.yaml", verbose=False)[0]
            if r.boxes.id is None:     # iz yok: ham tespitler döner, düşük güvenliler atılır
                r = r[r.boxes.conf >= self.det_conf]
        else:
            r = self.detector.predict(image_bgr, imgsz=self.imgsz, conf=self.det_conf, verbose=False)[0]
        t1 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        ids = r.boxes.id.int().tolist() if (track and r.boxes.id is not None) else [None] * len(r.boxes)
        boxes, crops = [], []
        for (x1, y1, x2, y2), c, tid in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), ids):
            px, py = (x2 - x1) * self.pad, (y2 - y1) * self.pad
            x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            x2, y2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            boxes.append(((x1, y1, x2, y2), c, tid))
            crops.append(rgb[y1:y2, x1:x2])
        probs = self.classify_probs(crops)
        # Videoda "levha değil" oyu (iz oylaması karar verir); tek fotoğrafta temkinli: "tanınmayan"
        probs = self.apply_color_check(probs, crops, [b for b, _, _ in boxes], image_bgr.shape,
                                       target=REJECT_CLASS if track else UNKNOWN_CLASS)
        t2 = time.perf_counter()
        self.timing = {"tespit_ms": (t1 - t0) * 1000, "siniflandirma_ms": (t2 - t1) * 1000}
        dets = [Detection(b, dc, int(p.argmax()), float(p.max()), CLASS_NAMES[int(p.argmax())], tid, p)
                for (b, dc, tid), p in zip(boxes, probs)]
        if self.has_reject and not track:
            from tracking import decide
            for d in dets:                    # "emin değilsen gizleme" kuralı (bkz. tracking.decide)
                if d.class_id == REJECT_CLASS:
                    c, conf = decide(d.probs)
                    if c != REJECT_CLASS:
                        d.class_id, d.cls_conf, d.name = c, conf, CLASS_NAMES[c]
            if not keep_rejected:
                dets = [d for d in dets if d.class_id != REJECT_CLASS]
        return dets

    _label_cache = {}

    @classmethod
    def _label(cls, text, color, fsize):
        """Türkçe karakterli etiketi küçük bir görüntü parçası olarak üretir (önbellekli)."""
        key = (text, color, fsize)
        img = cls._label_cache.get(key)
        if img is None:
            font = _font(fsize)
            tb = font.getbbox(text)
            w, h = tb[2] - tb[0] + 8, tb[3] - tb[1] + 8
            pil = Image.new("RGB", (w, h), color)
            ImageDraw.Draw(pil).text((4, 4 - tb[1]), text, fill=(255, 255, 255), font=font)
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            if len(cls._label_cache) > 2000:
                cls._label_cache.clear()
            cls._label_cache[key] = img
        return img

    @classmethod
    def draw(cls, image_bgr, detections, min_score=0.0):
        """Kutular OpenCV ile çizilir; tüm kareyi PIL'e çevirmekten ~5 kat hızlı."""
        out = image_bgr.copy()
        H, W = out.shape[:2]
        fsize = max(14, H // 45)
        for det in detections:
            if det.score < min_score:
                continue
            color = LIGHT_COLORS.get(det.class_id) or CATEGORY_COLORS.get(CLASS_TO_CATEGORY.get(det.class_id, ""),
                                                                          (120, 120, 120))
            bgr = (color[2], color[1], color[0])
            x1, y1, x2, y2 = map(int, det.box)
            lw = max(2, fsize // 7)
            cv2.rectangle(out, (x1, y1), (x2, y2), bgr, lw)
            lab = cls._label(f"{det.name}  %{det.cls_conf * 100:.0f}", color, fsize)
            lh, lwid = lab.shape[:2]
            # Etiket kutunun YANINA: aynı direkteki üst üste levhaları örtmez; sağda yer yoksa sola
            tx = x2 + lw + 2
            if tx + lwid > W:
                tx = max(0, x1 - lw - 2 - lwid)
            ty = min(max(0, y1), H - lh)
            lwid = min(lwid, W - tx)
            out[ty:ty + lh, tx:tx + lwid] = lab[:, :lwid]
        return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="sonuc.jpg")
    ap.add_argument("--classifier", default="resnet18")
    args = ap.parse_args()
    rec = TrafficSignRecognizer(classifier=args.classifier)
    img = cv2.imread(args.image)
    dets = rec(img)
    for det in dets:
        print(f"{det.name:35s} tespit %{det.det_conf * 100:.0f}  sınıf %{det.cls_conf * 100:.0f}  {det.box}")
    print(rec.timing)
    cv2.imwrite(args.out, rec.draw(img, dets))


if __name__ == "__main__":
    main()
