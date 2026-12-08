"""Videoda levha takibi: aynı fiziksel levhayı kareler boyunca tek levha olarak sayar.

YOLO + ByteTrack her tespite bir iz numarası verir. Bu modül her iz için:
  - sınıf olasılıklarını toplar (oylama): kareden kareye sınıfın "zıplaması" engellenir
  - en az `min_frames` karede görülmeyen izleri saymaz (tek karelik yanlış tespitler elenir)
  - "Levha değil" oyu kazanan izleri saymaz ve göstermez
  - her iz için en net kesiti saklar (galerideki ekran görüntüsü)
  - ekranda bir kez gösterilen izi, tespit kaçsa da ekrandan çıkana kadar tutar (hold)

Videoda ileri/geri atlandığında ByteTrack sıfırlanır ve iz numaraları yeniden başlar; bu yüzden
izler (bölüm_no, iz_no) çiftiyle tutulur.
"""
from dataclasses import dataclass, field

import numpy as np

from classes import CATEGORIES, CLASS_NAMES, NUM_CLASSES, REJECT_CLASS, UNKNOWN_CLASS

CLASS_TO_CATEGORY = {c: cat for cat, ids in CATEGORIES.items() for c in ids}
REJECT_SHARE = 0.5   # "Levha değil" kararı için oyların en az bu kadarı gerekir
# Sınıfa özel en düşük iz güveni. DUR kırmızı çerçeve kontrolüne uymadığı için (içi kırmızı)
# kırmızı logolar/lekeler sıkça "Dur" sanılıyordu; yanlış izlerin güveni çoğunlukla düşük
# (%25-72), gerçek DUR izlerininki %78 ve üstü (rapor Bölüm 8.12).
CLASS_MIN_CONF = {14: 0.75}


def confident(cls, conf):
    return conf >= CLASS_MIN_CONF.get(cls, 0.0)


def decide(probs):
    """Oylama sonucu (sınıf, güven).

    "Emin değilsen gizleme": "Levha değil" yalnızca oyların yarıdan fazlasını alırsa kazanır.
    Az farkla kazanırsa iz "Tanınmayan levha" olarak gösterilir; gerçek bir levhayı gizlemek,
    ona "tanınmayan" demekten çok daha kötü bir hatadır.
    """
    total = max(float(probs.sum()), 1e-9)
    cls = int(probs.argmax())
    if cls == REJECT_CLASS and probs[REJECT_CLASS] / total < REJECT_SHARE and len(probs) > UNKNOWN_CLASS:
        return UNKNOWN_CLASS, float(probs[REJECT_CLASS] / total)
    return cls, float(probs[cls] / total)


@dataclass
class Track:
    key: tuple
    first_frame: int
    first_t: float
    last_t: float = 0.0
    n: int = 0
    probs: np.ndarray = None
    best_score: float = -1.0
    best_crop: np.ndarray = None
    best_frame: int = 0
    best_t: float = 0.0
    best_box: tuple = None
    frames: list = field(default_factory=list)    # (kare, zaman, kutu, tespit_guveni)
    wrong: bool = False                            # kullanıcı "yanlış tespit" dedi
    samples: list = field(default_factory=list)    # geri bildirim için birkaç sıkı kesit
    override: int = None                           # kullanıcının elle verdiği sınıf (oylamanın önüne geçer)
    shown_det: object = None                       # ekranda son çizilen kutu (Detection); None: hiç gösterilmedi
    shown_k: int = -1                              # son çizildiği kare

    @property
    def cls(self):
        return self.override if self.override is not None else decide(self.probs)[0]

    @property
    def conf(self):
        return 1.0 if self.override is not None else decide(self.probs)[1]

    @property
    def name(self):
        return CLASS_NAMES[self.cls]

    @property
    def category(self):
        return CLASS_TO_CATEGORY.get(self.cls, "")

    @property
    def label(self):
        """Listede/galeride görünen ad. Trafik ışığının rengi değiştiği için tek kalem: "Trafik ışığı"."""
        return "Trafik ışığı" if self.category == "Trafik ışığı" else self.name


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


class SignTracker:
    """Videoda geri/ileri atlansa bile her fiziksel levhayı bir kez sayar.

    Atlamada ByteTrack sıfırlanır ve aynı levhaya yeni iz numarası verir. Bunu yakalamak için
    her karede hangi izin nerede görüldüğü dizinde tutulur: video tekrar aynı karelerden
    geçerken yeni iz, o karede aynı konumda daha önce görülmüş bir izle örtüşüyorsa ikisi
    birleştirilir. Aynı kare ikinci kez işlenince sayıma ve tespit kayıtlarına eklenmez.
    """

    REVISIT_WINDOW = 4      # kare: "her 2./3. kare" seçenekleri farklı kareleri işleyebilir
    REVISIT_IOU = 0.3

    def __init__(self, min_frames=3, margin=0.15):
        self.min_frames = min_frames
        self.margin = margin
        self.segment = 0
        self.tracks = {}
        self._single = 0
        self.alias = {}          # ByteTrack anahtarı -> birleştirildiği iz anahtarı
        self.index = {}          # kare -> [(iz anahtarı, kutu)]
        self.checked = set()     # tekrar ziyaret kontrolü bitmiş (eşleşmeyen) anahtarlar
        self.merged = 0

    def new_segment(self):
        """Videoda atlama yapıldı: iz numaraları yeniden başlar."""
        self.segment += 1

    def key_of(self, d):
        """Tespitin bağlı olduğu iz anahtarı (ByteTrack numarası + birleştirmeler)."""
        if d.track_id is None:
            return None
        k = (self.segment, d.track_id)
        return self.alias.get(k, k)

    def was_shown(self, d):
        """Bu tespit, ekranda daha önce gösterilmiş bir ize mi ait?"""
        tr = self.tracks.get(self.key_of(d))
        return tr is not None and tr.shown_det is not None

    # Gösterilmiş iz, tespit gelmeyen karelerde son hızıyla ilerletilip çizilir ve kutu ekranın kenarına
    # değince (ışık/levha ekrandan çıkıyor) bırakılır. HOLD_MAX: tespit gelmeden en çok kaç saniye
    # tutulacağı; None = süre sınırı yok, yalnızca ekrandan çıkınca (ya da videoda atlanınca) bırakılır.
    HOLD_MAX = None
    HOLD_EDGE = 4           # piksel: son görülen kutu kenara bu kadar yakınsa ekrandan çıkıyor demektir
    HOLD_VEL_WINDOW = 0.6   # sn: hız, son görülmeden bu kadar önceki kutuya göre hesaplanır

    def _predict(self, tr, t, W, H):
        """Gösterilmiş izin t anındaki tahmini kutusu; ekrandan çıktıysa (ya da süre sınırı dolduysa) None."""
        k1, t1, b1, _ = tr.frames[-1]
        if t <= t1 or (self.HOLD_MAX is not None and t - t1 > self.HOLD_MAX):
            return None
        e = self.HOLD_EDGE
        if b1[0] <= e or b1[1] <= e or b1[2] >= W - e or b1[3] >= H - e:
            return None                        # son görüldüğünde zaten kenardaydı: ekrandan çıkıyor
        cx, cy = (b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2
        bw, bh = b1[2] - b1[0], b1[3] - b1[1]
        vx = vy = 0.0
        grow = 1.0
        old = [f for f in tr.frames[:-1] if t1 - self.HOLD_VEL_WINDOW <= f[1] < t1]
        if old:
            _, t0, b0, _ = old[0]
            dt = max(t1 - t0, 1e-3)
            vx = ((b1[0] + b1[2]) - (b0[0] + b0[2])) / 2 / dt
            vy = ((b1[1] + b1[3]) - (b0[1] + b0[3])) / 2 / dt
            grow = min(max(bh / max(b0[3] - b0[1], 1), 0.5), 2.0) ** (1 / dt)
        dt = t - t1
        sc = min(grow ** dt, 3.0)
        cx, cy, bw, bh = cx + vx * dt, cy + vy * dt, bw * sc, bh * sc
        box = (int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2))
        if box[0] < 0 or box[1] < 0 or box[2] > W or box[3] > H:
            return None                        # tahmini kutu ekrandan çıktı
        return box

    def _holdable(self, key, tr, k):
        return (tr.shown_det is not None and not tr.wrong and key[0] == self.segment and bool(tr.frames)
                and tr.frames[-1][0] < k and self.visible(tr))

    def _find_held(self, key, k, t, box, W, H):
        """Yeni iz numarası, tutulmakta olan (gösterilmiş) bir izin tahmini yerinde mi? Öyleyse o iz."""
        best, best_iou = None, 0.3
        for other, o in self.tracks.items():
            if other == key or not self._holdable(other, o, k):
                continue
            pb = self._predict(o, t, W, H)
            if pb is not None and _iou(box, pb) >= best_iou:
                best, best_iou = other, _iou(box, pb)
        return best

    def held(self, k, t, dets, frame_shape):
        """Bu karede tespit edilmeyen ama daha önce gösterilmiş izler: [(Detection, iz)].

        Kutu son hızıyla ilerletilir ve büyüme oranıyla ölçeklenir (yaklaşan ışık büyür, kenara kayar).
        Bu karedeki bir tespitle çakışıyorsa (aynı nesne, henüz bağlanmamış başka iz) çizilmez.
        """
        from pipeline import Detection
        H, W = frame_shape[:2]
        now = [tuple(d.box) for d in dets]
        out = []
        for key, tr in self.tracks.items():
            if tr.shown_k == k or not self._holdable(key, tr, k):
                continue
            box = self._predict(tr, t, W, H)
            if box is None or any(_iou(box, b) >= 0.2 for b in now):
                continue
            sd = tr.shown_det
            out.append((Detection(box, sd.det_conf, sd.class_id, sd.cls_conf, sd.name), tr))
        return out

    def visible(self, tr):
        return (tr.n >= self.min_frames and tr.cls != REJECT_CLASS and not tr.wrong
                and (tr.override is not None or confident(tr.cls, tr.conf)))

    def _find_previous(self, key, k, box):
        """Bu karede (±pencere) aynı konumda görülmüş, başka bölüme ait bir iz var mı?"""
        best, best_iou = None, self.REVISIT_IOU
        for kk in range(k - self.REVISIT_WINDOW, k + self.REVISIT_WINDOW + 1):
            for other, ob in self.index.get(kk, ()):
                if other == key or other not in self.tracks or other[0] == key[0]:
                    continue
                v = _iou(box, ob)
                if v >= best_iou:
                    best, best_iou = other, v
        return best

    def _merge(self, src_key, dst_key):
        src, dst = self.tracks.pop(src_key), self.tracks[dst_key]
        seen = {f[0] for f in dst.frames}
        for f in src.frames:
            if f[0] not in seen:
                dst.frames.append(f)
                dst.n += 1
        dst.frames.sort()
        dst.probs += src.probs
        dst.first_t, dst.last_t = min(dst.first_t, src.first_t), max(dst.last_t, src.last_t)
        dst.wrong = dst.wrong or src.wrong
        if src.best_score > dst.best_score:
            dst.best_score, dst.best_crop, dst.best_frame = src.best_score, src.best_crop, src.best_frame
            dst.best_t, dst.best_box = src.best_t, src.best_box
        dst.samples = (dst.samples + src.samples)[:6]
        if src.shown_k > dst.shown_k:
            dst.shown_det, dst.shown_k = src.shown_det, src.shown_k
        for kk, lst in self.index.items():
            self.index[kk] = [(dst_key if a == src_key else a, b) for a, b in lst]
        for a, b in list(self.alias.items()):
            if b == src_key:
                self.alias[a] = dst_key
        self.alias[src_key] = dst_key
        self.merged += 1

    def update(self, k, t, dets, frame_rgb):
        """dets: Detection listesi (track_id ve probs dolu). Gösterilecek [(det, iz)] döndürür."""
        out = []
        h, w = frame_rgb.shape[:2]
        for d in dets:
            box = tuple(int(v) for v in d.box)
            if d.track_id is None:          # iz atanamadı: tek karelik geçici iz
                self._single += 1
                key = ("tek", self._single)
            else:
                key = self.alias.get((self.segment, d.track_id), (self.segment, d.track_id))
            # Tekrar ziyaret: bu bölümün izi, önceki bir bölümde aynı yerde görülmüş bir izle örtüşüyor mu?
            if key[0] == self.segment and key not in self.checked:
                prev = self._find_previous(key, k, box)
                if prev is not None:
                    if key in self.tracks:
                        self._merge(key, prev)
                    else:
                        self.alias[key] = prev
                    key = prev
            if key not in self.tracks and key[0] == self.segment:
                # Takip kısa süre koptu ve aynı nesneye yeni numara verdi: ekranda tutulan ize bağla
                held = self._find_held(key, k, t, box, w, h)
                if held is not None:
                    self.alias[key] = held
                    key = held
            tr = self.tracks.get(key)
            if tr is None:
                tr = self.tracks[key] = Track(key, k, t, probs=np.zeros_like(d.probs))
            self.index.setdefault(k, []).append((key, box))
            if any(f[0] == k for f in tr.frames):
                # Bu kare bu levha için daha önce işlendi (geri sarıldı): sayıma tekrar ekleme
                if self.visible(tr):
                    out.append((d, tr))
                continue
            tr.n += 1
            tr.first_t, tr.last_t = min(tr.first_t, t), max(tr.last_t, t)
            tr.probs += d.probs * d.det_conf
            tr.frames.append((k, t, box, float(d.det_conf)))
            score = d.det_conf * float(d.probs[tr.cls] if tr.cls < len(d.probs) else d.probs.max())
            x1, y1, x2, y2 = box
            size = (x2 - x1) * (y2 - y1)
            # En iyi kesit: güven ve boyut birlikte (uzaktaki küçük kare yerine yakın net kare)
            q = score * np.sqrt(size)
            if len(tr.samples) < 6 and tr.n % 4 == 1:
                tr.samples.append(frame_rgb[y1:y2, x1:x2].copy())
            if q > tr.best_score:
                mx, my = int((x2 - x1) * self.margin), int((y2 - y1) * self.margin)
                tr.best_crop = frame_rgb[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)].copy()
                tr.best_score, tr.best_frame, tr.best_t, tr.best_box = q, k, t, box
            if tr.n == self.min_frames and key[0] == self.segment:
                prev = self._find_fragment(key, tr)
                if prev is not None:
                    self._merge(key, prev)
                    key, tr = prev, self.tracks[prev]
            if self.visible(tr):
                out.append((d, tr))
        return out

    RELINK_GAP = 1.0        # sn: takip kısa süre kaybedip yeni numara verdiyse aynı levha say
    RELINK_DIST = 1.5       # kutu boyu cinsinden merkez uzaklığı

    def _find_fragment(self, key, tr):
        """Takibin kısa bir kopukluktan sonra aynı levhaya verdiği yeni izi bulur."""
        k0, t0, b0, _ = tr.frames[0]
        c0 = ((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2)
        size = max(b0[2] - b0[0], b0[3] - b0[1])
        best, best_d = None, self.RELINK_DIST * size
        for other, o in self.tracks.items():
            if other == key or other[0] != key[0] or o.wrong or not o.frames or o.cls != tr.cls:
                continue
            k1, t1, b1, _ = o.frames[-1]
            if not (0 <= t0 - t1 <= self.RELINK_GAP):
                continue
            c1 = ((b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2)
            dist = ((c0[0] - c1[0]) ** 2 + (c0[1] - c1[1]) ** 2) ** 0.5
            if dist <= best_d:
                best, best_d = other, dist
        return best

    def confirmed(self):
        return [tr for tr in self.tracks.values() if self.visible(tr)]

    def counts(self):
        """Levha türüne göre: [ad, kategori, adet, ilk görülme, en yüksek güven]"""
        agg = {}
        for tr in self.confirmed():
            a = agg.setdefault(tr.cls, [tr.name, tr.category, 0, tr.first_t, 0.0])
            a[2] += 1
            a[3] = min(a[3], tr.first_t)
            a[4] = max(a[4], tr.conf)
        return sorted(agg.values(), key=lambda r: r[3])

    def known_ratio(self):
        c = self.confirmed()
        return sum(tr.cls < NUM_CLASSES for tr in c), len(c)
