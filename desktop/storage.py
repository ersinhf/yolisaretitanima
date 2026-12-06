"""Tarama kayıtları: SQLite veritabanı ve CSV dışa aktarma.

Veriler proje klasöründe tutulur:
  kayitlar/veriler.db        - tüm taramalar ve tespitler
  kayitlar/ciktilar/         - işaretlenmiş görüntüler ve videolar
  kayitlar/disa_aktarim/     - CSV dosyaları (Excel'de doğrudan açılır)
"""
import csv
import functools
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS taramalar (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    tarih         TEXT NOT NULL,
    tur           TEXT NOT NULL,          -- fotoğraf / video / kamera
    kaynak        TEXT NOT NULL,          -- dosya yolu veya "Kamera 0"
    siniflandirici TEXT NOT NULL,
    kare_sayisi   INTEGER NOT NULL,
    sure_sn       REAL NOT NULL,
    levha_sayisi  INTEGER NOT NULL,       -- fotoğraf: tespit sayısı, video: farklı levha türü
    ozet          TEXT NOT NULL,          -- "Dur ×1, Hız sınırı 50 ×2"
    cikti         TEXT                    -- işaretlenmiş görüntü/video
);
CREATE TABLE IF NOT EXISTS tespitler (
    tarama_id     INTEGER NOT NULL REFERENCES taramalar(id) ON DELETE CASCADE,
    kare          INTEGER NOT NULL,
    zaman_sn      REAL NOT NULL,
    sinif_id      INTEGER NOT NULL,
    levha         TEXT NOT NULL,
    kategori      TEXT NOT NULL,
    sinif_guven   REAL NOT NULL,
    tespit_guven  REAL NOT NULL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER
);
CREATE INDEX IF NOT EXISTS ix_tespit_tarama ON tespitler(tarama_id);
CREATE TABLE IF NOT EXISTS levhalar (     -- her fiziksel levha bir satır (videoda takip edilen iz)
    tarama_id     INTEGER NOT NULL REFERENCES taramalar(id) ON DELETE CASCADE,
    iz            TEXT NOT NULL,
    sinif_id      INTEGER NOT NULL,
    levha         TEXT NOT NULL,
    kategori      TEXT NOT NULL,
    ilk_sn        REAL NOT NULL,
    son_sn        REAL NOT NULL,
    kare_sayisi   INTEGER NOT NULL,
    guven         REAL NOT NULL,
    en_iyi_kare   INTEGER NOT NULL,
    kesit         TEXT,                   -- levhanın ekran görüntüsü
    yanlis        INTEGER NOT NULL DEFAULT 0   -- kullanıcı "yanlış tespit" dedi
);
CREATE INDEX IF NOT EXISTS ix_levha_tarama ON levhalar(tarama_id);
"""


def locked(fn):
    """Arayüz ve tarama iş parçacığı aynı bağlantıyı kullanır: erişim sıraya konur."""
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        with self.lock:
            return fn(self, *a, **k)
    return wrapper


class Store:
    def __init__(self, root: Path):
        self.lock = threading.RLock()
        self.root = Path(root)
        self.out_dir = self.root / "ciktilar"
        self.crop_dir = self.root / "kesitler"
        self.export_dir = self.root / "disa_aktarim"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "veriler.db"
        self.con = sqlite3.connect(self.db_path, check_same_thread=False)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        self.con.commit()

    def _rel(self, path):
        """Çıktı yolları kayıt klasörüne göre göreli saklanır: proje taşınsa da bağlantılar çalışır."""
        if not path:
            return None
        try:
            return Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(path)

    def _abs(self, stored):
        if not stored:
            return None
        p = Path(stored)
        return str(p if p.is_absolute() else self.root / p)

    def output_path(self, source_name: str, ext: str) -> Path:
        stem = Path(source_name).stem[:40] or "kamera"
        return self.out_dir / f"{datetime.now():%Y%m%d_%H%M%S}_{stem}{ext}"

    @staticmethod
    def _summary(names):
        counts = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        return len(names), ", ".join(f"{k} ×{v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    @locked
    def add_scan(self, tur, kaynak, siniflandirici, kare_sayisi, sure_sn, detections, cikti, signs=()):
        """detections: [(kare, zaman_sn, Detection, kategori)] - kare kare tüm tespitler
        signs: tekil levhalar (dict: iz, sinif_id, levha, kategori, ilk_sn, son_sn, kare_sayisi,
               guven, en_iyi_kare, kesit) - adet sayımı bunlardan yapılır"""
        levha_sayisi, ozet = self._summary([g["levha"] for g in signs])
        cur = self.con.execute(
            "INSERT INTO taramalar (tarih, tur, kaynak, siniflandirici, kare_sayisi, sure_sn, "
            "levha_sayisi, ozet, cikti) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), tur, str(kaynak), siniflandirici,
             kare_sayisi, round(sure_sn, 2), levha_sayisi, ozet or "levha bulunamadı",
             self._rel(cikti)))
        sid = cur.lastrowid
        self.con.executemany(
            "INSERT INTO levhalar (tarama_id, iz, sinif_id, levha, kategori, ilk_sn, son_sn, kare_sayisi, "
            "guven, en_iyi_kare, kesit) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(sid, g["iz"], g["sinif_id"], g["levha"], g["kategori"], round(g["ilk_sn"], 3), round(g["son_sn"], 3),
              g["kare_sayisi"], round(g["guven"], 4), g["en_iyi_kare"], self._rel(g.get("kesit"))) for g in signs])
        self.con.executemany(
            "INSERT INTO tespitler VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [(sid, k, round(t, 3), d.class_id, d.name, cat, round(d.cls_conf, 4), round(d.det_conf, 4),
              *map(int, d.box)) for k, t, d, cat in detections])
        self.con.commit()
        return sid

    @locked
    def scans(self):
        rows = self.con.execute(
            "SELECT id, tarih, tur, kaynak, levha_sayisi, ozet, cikti, kare_sayisi, sure_sn "
            "FROM taramalar ORDER BY id DESC").fetchall()
        return [r[:6] + (self._abs(r[6]),) + r[7:] for r in rows]

    @locked
    def detections(self, scan_id):
        return self.con.execute(
            "SELECT kare, zaman_sn, levha, kategori, sinif_guven, tespit_guven, x1, y1, x2, y2 "
            "FROM tespitler WHERE tarama_id=? ORDER BY kare", (scan_id,)).fetchall()

    @locked
    def video_summary(self, scan_id):
        """Videoda her levha türü: kaç karede görüldü, ilk/son görülme anı, en yüksek güven."""
        return self.con.execute(
            "SELECT levha, COUNT(*), MIN(zaman_sn), MAX(zaman_sn), MAX(sinif_guven * tespit_guven) "
            "FROM tespitler WHERE tarama_id=? GROUP BY levha ORDER BY MIN(zaman_sn)", (scan_id,)).fetchall()

    @locked
    def signs(self, scan_id):
        rows = self.con.execute(
            "SELECT iz, levha, kategori, ilk_sn, son_sn, kare_sayisi, guven, en_iyi_kare, kesit, yanlis "
            "FROM levhalar WHERE tarama_id=? ORDER BY ilk_sn", (scan_id,)).fetchall()
        return [r[:8] + (self._abs(r[8]), r[9]) for r in rows]

    @locked
    def mark_wrong(self, scan_id, iz):
        """Bir levhayı yanlış tespit olarak işaretler ve taramanın özetini yeniden hesaplar."""
        self.con.execute("UPDATE levhalar SET yanlis=1 WHERE tarama_id=? AND iz=?", (scan_id, iz))
        names = [r[0] for r in self.con.execute(
            "SELECT levha FROM levhalar WHERE tarama_id=? AND yanlis=0", (scan_id,))]
        n, ozet = self._summary(names)
        self.con.execute("UPDATE taramalar SET levha_sayisi=?, ozet=? WHERE id=?",
                         (n, ozet or "levha bulunamadı", scan_id))
        self.con.commit()

    @locked
    def relabel(self, scan_id, iz, sinif_id, levha, kategori):
        """Kullanıcının düzelttiği levha adını kaydeder ve taramanın özetini yeniden hesaplar."""
        self.con.execute("UPDATE levhalar SET sinif_id=?, levha=?, kategori=?, yanlis=0 WHERE tarama_id=? AND iz=?",
                         (sinif_id, levha, kategori, scan_id, iz))
        # Not: kare bazlı 'tespitler' tablosu iz numarası tutmadığından güncellenmez; doğru ad
        # 'levhalar' tablosunda ve özette yer alır (CSV'deki levhalar dosyası da buradan gelir).
        names = [r[0] for r in self.con.execute(
            "SELECT levha FROM levhalar WHERE tarama_id=? AND yanlis=0", (scan_id,))]
        n, ozet = self._summary(names)
        self.con.execute("UPDATE taramalar SET levha_sayisi=?, ozet=? WHERE id=?", (n, ozet or "levha bulunamadı", scan_id))
        self.con.commit()

    @locked
    def delete(self, scan_ids):
        self.con.executemany("DELETE FROM taramalar WHERE id=?", [(i,) for i in scan_ids])
        self.con.commit()

    @locked
    def stats(self):
        n, = self.con.execute("SELECT COUNT(*) FROM taramalar").fetchone()
        m, = self.con.execute("SELECT COUNT(*) FROM tespitler").fetchone()
        return n, m

    @locked
    def export_csv(self):
        """Excel (Türkçe) ile doğrudan açılır: UTF-8 BOM ve ';' ayırıcı."""
        self.export_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        p1 = self.export_dir / f"taramalar_{stamp}.csv"
        p2 = self.export_dir / f"tespitler_{stamp}.csv"
        p3 = self.export_dir / f"levhalar_{stamp}.csv"
        with open(p3, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Tarama no", "Tarih", "Kaynak", "Levha no", "Levha", "Kategori", "İlk görülme (sn)",
                        "Son görülme (sn)", "Kare sayısı", "Güven", "Ekran görüntüsü", "Yanlış tespit"])
            for row in self.con.execute(
                    "SELECT t.id, t.tarih, t.kaynak, l.iz, l.levha, l.kategori, l.ilk_sn, l.son_sn, l.kare_sayisi, "
                    "l.guven, l.kesit, l.yanlis FROM levhalar l JOIN taramalar t ON t.id = l.tarama_id "
                    "ORDER BY t.id, l.ilk_sn"):
                row = row[:10] + (self._abs(row[10]), "evet" if row[11] else "")
                w.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in row])
        with open(p1, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Tarama no", "Tarih", "Tür", "Kaynak", "Sınıflandırıcı", "Kare sayısı",
                        "Süre (sn)", "Levha sayısı", "Özet", "Çıktı dosyası"])
            for row in self.con.execute(
                    "SELECT id, tarih, tur, kaynak, siniflandirici, kare_sayisi, sure_sn, levha_sayisi, "
                    "ozet, cikti FROM taramalar ORDER BY id"):
                row = row[:9] + (self._abs(row[9]),)
                w.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in row])
        with open(p2, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["Tarama no", "Tarih", "Kaynak", "Kare", "Zaman (sn)", "Levha", "Kategori",
                        "Sınıf güveni", "Tespit güveni", "x1", "y1", "x2", "y2"])
            for row in self.con.execute(
                    "SELECT t.id, t.tarih, t.kaynak, d.kare, d.zaman_sn, d.levha, d.kategori, "
                    "d.sinif_guven, d.tespit_guven, d.x1, d.y1, d.x2, d.y2 "
                    "FROM tespitler d JOIN taramalar t ON t.id = d.tarama_id ORDER BY t.id, d.kare"):
                # Türkçe Excel ondalık ayırıcı olarak virgül bekler
                w.writerow([str(v).replace(".", ",") if isinstance(v, float) else v for v in row])
        return p1, p2, p3
