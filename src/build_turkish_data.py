"""Türkiye ek sınıfları (45-59) için eğitim verisi üretir.

Kaynaklar
  1. Roboflow "Trafik işaretleri veriseti" (Gökhan E, CC BY 4.0): gerçek Türkiye yol fotoğrafları,
     YOLOv8 kutuları -> kesitler. Kendi eğitim/doğrulama/test bölümleri korunur.
  2. Wikimedia Türk levhası çizimlerinden sentetik görüntüler (çizim kodu olan sınıflar)
  3. İstanbul videosunun ilk yarısında alt etiketlenmiş izler (taninmayan_tur)
  4. ETÜ Trafik Levhaları Veri Kümesi (Roboflow, CC BY 4.0): Türkiye'de araç kamerasıyla çekilmiş
     848x430 kareler. Etiketlerin çoğu çokgen olarak kaydedilmiş; çokgenin dış kutusu kullanılır.

Roboflow sınıfları bizim sınıflarımıza eşlenir; trafik ışıkları (kırmızı/sarı/yeşil) kendi
sınıflarına (163-165) gider. Sarı ışık örneği az olduğu için kırmızıdan renk kaydırmayla çoğaltılır.

Kullanım:  python src/build_turkish_data.py
Çıktı:     data/cache/tr_{48,112}{,_clahe}.npz  (X_train, y_train, X_val, y_val, X_rftest, y_rftest)
"""
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from classes import CLASS_NAMES, REJECT_CLASS, TR_FIRST, TURKISH_EXTRA, tr_codes
from make_turkish_synthetic import FLUO_FRAME_CODES, add_fluo_frame, background_pool, load_sign, render
from preprocess import prepare_crop

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RF = DATA / "roboflow_tr"
rng = np.random.default_rng(1)

RF_MAP = {   # Roboflow sınıf adı -> bizim sınıf numaramız (örnek kesitlere bakılarak doğrulandı)
    "20": 0, "30": 1, "dur": 14, "girisyok": 17,
    "sag": 33, "sol": 34, "ilerisag": 36, "ilerisol": 37,
    "parkyasak": 45, "sagadonulmez": 47, "soladonulmez": 48, "durak": 58, "park": 59,
    "kirmizi": 163, "sari": 164, "yesil": 165,      # trafik ışıkları
}
LIGHT_RED, LIGHT_YELLOW = 163, 164
ETU = DATA / "etu_tr"
ETU_MAP = {  # ETÜ sınıf adı -> bizim sınıf numaramız (örnek kesitlere bakılarak doğrulandı)
    "b14a_yaya_gecidi": 60, "b22_durak": 58, "p2_durak_ve_park_yasak": 46,
    "t12_okul_gecidi": 61,            # kesitler mavi kare okul geçidi (B-14b) levhası
    "t16_isikli_isaret_cihazi": 26, "t1a_saga_tehlikeli_viraj": 20, "t1b_sola_tehlikeli_viraj": 19,
    "t20_dikkat": 18, "t21_kontrolsuz_kavsak": 75, "t22b_anayol_tali_kavsak_sag": 56,
    "t22c_anayol_tali_kavsak_sol": 57, "t25_kontrollu_demiryolu": 78, "t27a_kontrolsuz_demiryolu": 80,
    "t28a_demiryolu_hemzemin_sag": 159, "t28b_demiryolu_hemzemin_sol": 159,
    "t33a_tehlikeli_viraj": 160, "t33c_tehlikeli_viraj": 160,
    "t34b_refuj_basi_sol": 161, "t35_donus_adasi": 162, "t7_kasis": 22, "tt1_yol_ver": 13,
    "tt26c_u_donusu_yapilmaz": 49, "tt29a30km_hiz_siniri": 1, "tt29a50km_hiz_siniri": 2,
    "tt29a70km_hiz_siniri": 4, "tt29b_okul_bolgesi": 106, "tt2_dur": 14, "tt35d_ileri_ve_saga": 36,
    "tt35e_ileri_ve_sola": 37, "tt36a_sagdan_gidiniz": 38, "tt37_ada_etrafinda_donunuz": 40,
    # Kullanılmayanlar: tt26b_sola_donulmez (kesitlerdeki ok sağa dönüyor, etiket şüpheli),
    # t33f_onarim_yaklasim (kesitler tutarsız)
}
MIN_PX = 8   # 416x416'ya gerilmiş görüntülerde bundan küçük kutular okunamaz


def roboflow_crops(split):
    names = yaml.safe_load((RF / "data.yaml").read_text(encoding="utf-8"))["names"]
    out = []
    for lf in sorted((RF / split / "labels").glob("*.txt")):
        imgs = list((RF / split / "images").glob(lf.stem + ".*"))
        if not imgs:
            continue
        img = None
        for line in lf.read_text().splitlines():
            if not line.strip():
                continue
            c, xc, yc, w, h = line.split()[:5]
            cls = RF_MAP.get(names[int(c)])
            if cls is None:
                continue
            if img is None:
                img = cv2.cvtColor(cv2.imread(str(imgs[0])), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
            if max(w, h) < MIN_PX:
                continue
            x1, y1 = max(0, int(xc - w / 2)), max(0, int(yc - h / 2))
            x2, y2 = min(W, int(round(xc + w / 2))), min(H, int(round(yc + h / 2)))
            crop = img[y1:y2, x1:x2]
            if crop.size:
                out.append((cls, crop))
    return out


def yolo_boxes(text):
    """YOLO etiket satırları: kutu (sınıf xc yc w h) veya çokgen (sınıf x1 y1 x2 y2 ...) -> dış kutu."""
    for line in text.splitlines():
        p = line.split()
        if len(p) == 5:
            c, xc, yc, w, h = int(p[0]), *map(float, p[1:])
            yield c, xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        elif len(p) >= 7 and len(p) % 2 == 1:
            v = np.array(p[1:], dtype=float).reshape(-1, 2)
            yield int(p[0]), v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max()


def etu_crops(split, min_px=12):
    if not ETU.exists():
        return []
    names = yaml.safe_load((ETU / "data.yaml").read_text(encoding="utf-8"))["names"]
    out = []
    for lf in sorted((ETU / split / "labels").glob("*.txt")):
        imgs = list((ETU / split / "images").glob(lf.stem + ".*"))
        img = None
        for c, x1, y1, x2, y2 in yolo_boxes(lf.read_text()) if imgs else ():
            cls = ETU_MAP.get(names[c])
            if cls is None:
                continue
            if img is None:
                img = cv2.cvtColor(cv2.imread(str(imgs[0])), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]
            x1, y1 = max(0, int(x1 * W)), max(0, int(y1 * H))
            x2, y2 = min(W, int(round(x2 * W))), min(H, int(round(y2 * H)))
            if max(x2 - x1, y2 - y1) >= min_px:
                out.append((cls, img[y1:y2, x1:x2]))
    return out


def synthetic(per_sign_train=150, per_sign_val=25):
    bg_tr = background_pool(set(range(0, 300)), rng, 300)
    bg_va = background_pool(set(range(300, 600)), rng, 100)
    tr, va = [], []
    for i, (_, code, _) in enumerate(TURKISH_EXTRA):
        codes = tr_codes(code)
        if not codes:
            continue
        signs = {c: load_sign(c) for c in codes}
        cls = TR_FIRST + i

        def variant():   # varyantlardan biri; okul bölgesi levhalarının yarısı fosforlu çerçeveli
            c = codes[rng.integers(len(codes))]
            return add_fluo_frame(signs[c], rng) if c in FLUO_FRAME_CODES and rng.random() < 0.5 else signs[c]
        tr += [(cls, render(variant(), bg_tr[rng.integers(len(bg_tr))], rng)) for _ in range(per_sign_train)]
        va += [(cls, render(variant(), bg_va[rng.integers(len(bg_va))], rng)) for _ in range(per_sign_val)]
    return tr, va


def video_subtyped():
    out = []
    for lab_file in sorted((DATA / "video_madencilik").glob("*/etiketler.json")):   # yalnızca eğitim yarısı
        d = lab_file.parent
        labels = json.loads(lab_file.read_text(encoding="utf-8"))
        tracks = json.loads((d / "izler.json").read_text(encoding="utf-8"))["izler"]
        for tid, cls in labels.get("taninmayan_tur", {}).items():
            if cls is None:
                continue
            for k in tracks[tid]["kesitler"]:
                img = cv2.imread(str(d / "kesitler" / k))
                if img is not None:
                    out.append((cls, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def yellow_from_red(items, n):
    """Sarı ışık örneği çok az (13): kırmızı ışık kesitlerinden üretilir.

    Gerçek ışıkta kırmızı üstte, sarı ortada yanar. Yalnızca rengi değiştirmek "üstte yanan turuncu
    lamba = sarı" gibi yanlış ve tehlikeli bir kural öğretir (soluk kırmızı ışık sarı sanılabilir).
    Bu yüzden dikey kasalı kesit üçe bölünür: yanan üst lamba sarıya boyanıp ortaya taşınır, üst
    ve alt bölmeye kasanın sönük alt lambası konur. Sonuç: üst sönük, orta sarı, alt sönük."""
    def lit_mask(hsv):
        return ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 80)

    usable = []
    for c, img in items:
        h, w = img.shape[:2]
        if c != LIGHT_RED or h < 1.8 * w or h < 24:
            continue                       # yalnızca dikey, lambaları ayırt edilebilir kasalar
        t = h // 3
        lit = lit_mask(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
        if lit[:t].mean() >= 0.06 and lit[t:2 * t].mean() < 0.02 and lit[2 * t:].mean() < 0.02:
            usable.append(img)
    out = []
    for i in range(n):
        img = usable[i % len(usable)]
        h = img.shape[0]
        t = h // 3
        top, bot = img[:t], img[2 * t:3 * t]
        hsv = cv2.cvtColor(top, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[..., 0][lit_mask(hsv)] = rng.integers(17, 27)
        lamp = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        res = img.copy()
        res[:t] = bot                      # üst lamba sönük
        res[t:2 * t] = lamp                # orta lamba sarı yanıyor
        res[2 * t:3 * t] = bot             # alt lamba sönük
        out.append((LIGHT_YELLOW, res))
    print(f"  sarı üretimi için uygun kırmızı kesit: {len(usable)}")
    return out


def user_labels():
    """Uygulamada 'Levhayı etiketle…' ile kaydedilen kesitler: data/etiketli_kesitler/<sınıf>/"""
    out = []
    d = DATA / "etiketli_kesitler"
    for cls_dir in sorted(d.iterdir()) if d.exists() else []:
        if cls_dir.is_dir() and cls_dir.name.isdigit():
            for p in sorted(cls_dir.glob("*.png")):
                img = cv2.imread(str(p))
                if img is not None:
                    out.append((int(cls_dir.name), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def external_crops(split, cap=None):
    """MTSD (src/mtsd_crops.py) ve DFG (src/dfg_crops.py) kesitleri: data/{mtsd,dfg}/kesitler/<bölüm>/<sınıf>/.
    cap: kaynak başına sınıf başına en fazla bu kadar örnek (bol sınıflar baskın olmasın)."""
    out = []
    for src in ("mtsd", "dfg"):
        d = DATA / src / "kesitler" / split
        for cls_dir in sorted(d.iterdir()) if d.exists() else []:
            files = sorted(cls_dir.glob("*.png"))
            if cap and len(files) > cap:
                files = [files[i] for i in sorted(rng.choice(len(files), cap, replace=False))]
            for f in files:
                img = cv2.imread(str(f))
                if img is not None:
                    out.append((int(cls_dir.name), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def ttlr_crops(split):
    """TTLR v2 trafik ışığı kesitleri (src/ttlr_crops.py): data/ttlr_v2/kesitler/<bölüm>/<sınıf>/"""
    out = []
    d = DATA / "ttlr_v2" / "kesitler" / split
    for cls_dir in sorted(d.iterdir()) if d.exists() else []:
        for f in sorted(cls_dir.glob("*.png")):
            img = cv2.imread(str(f))
            if img is not None:
                out.append((int(cls_dir.name), cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dis", action="store_true",
                    help="MTSD ve DFG kesitlerini de ekle; önbellek tr_dis_* adıyla yazılır (eski tr_* korunur)")
    ap.add_argument("--dis-cap", type=int, default=300, help="kaynak ve sınıf başına en fazla örnek")
    ap.add_argument("--ttlr", action="store_true",
                    help="TTLR trafik ışığı kesitlerini de ekle; önbellek adına _ttlr eklenir")
    args = ap.parse_args()
    rf_tr, rf_va, rf_te = roboflow_crops("train"), roboflow_crops("valid"), roboflow_crops("test")
    syn_tr, syn_va = synthetic()
    vid = video_subtyped()
    usr = user_labels()
    etu_tr, etu_va, etu_te = etu_crops("train"), etu_crops("valid"), etu_crops("test")
    print(f"ETÜ kesit: eğitim {len(etu_tr)}, doğrulama {len(etu_va)}, test {len(etu_te)}")
    print(f"Roboflow kesit: eğitim {len(rf_tr)}, doğrulama {len(rf_va)}, test {len(rf_te)}")
    print(f"Sentetik: eğitim {len(syn_tr)}, doğrulama {len(syn_va)} · video (ilk yarı): {len(vid)} · "
          f"kullanıcı etiketi: {len(usr)}")
    yel_real = [x for x in rf_tr if x[0] == LIGHT_YELLOW]
    yel_syn = yellow_from_red(rf_tr, 250)
    print(f"Sarı ışık: gerçek {len(yel_real)} (x6), kırmızıdan üretilen {len(yel_syn)}")
    train = rf_tr + syn_tr + vid * 4 + usr * 4 + etu_tr * 2 + yel_real * 5 + yel_syn
    val = rf_va + syn_va + etu_va
    dis_tr, dis_va = [], []
    if args.dis:
        dis_tr, dis_va = external_crops("train", args.dis_cap), external_crops("val", args.dis_cap // 4)
        print(f"Dış veri (MTSD + DFG): eğitim {len(dis_tr)}, doğrulama {len(dis_va)}")
        train += dis_tr
        val += dis_va
    if args.ttlr:
        tl_tr, tl_va = ttlr_crops("train"), ttlr_crops("val")
        print(f"TTLR ışık kesiti: eğitim {len(tl_tr)} (x2), doğrulama {len(tl_va)}")
        train += tl_tr * 2
        val += tl_va
    tag = "tr_dis" if args.dis else "tr"
    if args.ttlr:
        tag += "_ttlr"
    cnt = Counter(c for c, _ in train)
    print("Eğitimde sınıf başına örnek (Türkiye ek sınıfları ve diğerleri):")
    for c in sorted(cnt):
        print(f"  {c:2d} {CLASS_NAMES[c]:36s} {cnt[c]}")
    for size in (48, 112):
        for clahe in (False, True):
            arr = {}
            for split, items in (("train", train), ("val", val), ("rftest", rf_te), ("etutest", etu_te)):
                arr[f"X_{split}"] = np.stack([prepare_crop(img, size, clahe) for _, img in items]).astype(np.uint8)
                arr[f"y_{split}"] = np.array([c for c, _ in items], dtype=np.int64)
            np.savez(DATA / "cache" / f"{tag}_{size}{'_clahe' if clahe else ''}.npz", **arr)
    meta = {"roboflow": {"egitim": len(rf_tr), "dogrulama": len(rf_va), "test": len(rf_te)},
            "sentetik": {"egitim": len(syn_tr), "dogrulama": len(syn_va)}, "video_ilk_yari": len(vid),
            "etu": {"egitim": len(etu_tr), "dogrulama": len(etu_va), "test": len(etu_te)},
            "dis_veri": {"egitim": len(dis_tr), "dogrulama": len(dis_va)},
            "sinif_basina_egitim": {CLASS_NAMES[c]: n for c, n in sorted(cnt.items())}}
    (DATA / "cache" / f"{tag}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Hazır.")


if __name__ == "__main__":
    main()
