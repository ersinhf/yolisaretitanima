"""MTSD'den yalnızca işimize yarayan görüntüleri indirir (zip'in tamamını değil).

Mapillary'nin zip dosyaları 9-11 GB. Sunucu bayt aralığı isteklerini (HTTP Range) desteklediği için
önce her zip'in sonundaki içindekiler listesini okuyup sonra yalnızca seçilen görüntüleri tek tek çekiyoruz.

Seçim: bizim sınıflarımıza eşlenen (external_mapping.MTSD_TO_OURS), kapalı/belirsiz olmayan ve en az
20 px'lik levhalar. Her sınıftan en fazla --cap örnek toplanana kadar, en çok eksik örnek getiren görüntü
seçilir (açgözlü seçim).

İndirme bağlantıları kişiye özel ve süreli olduğu için diske yazılmaz; ortam değişkeninden okunur:
    MTSD_URLS="train0=<url>\ntrain1=<url>\ntrain2=<url>\nval=<url>"
    python src/mtsd_fetch.py --cap 150
"""
import argparse
import collections
import json
import os
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from external_mapping import MTSD_TO_OURS  # noqa: E402

MTSD = ROOT / "data" / "mtsd"
ANN = MTSD / "mtsd_v2_fully_annotated" / "annotations"
IMG_DIR = MTSD / "images"


def usable(o):
    p, b = o["properties"], o["bbox"]
    return (o["label"] in MTSD_TO_OURS and not (p["ambiguous"] or p["dummy"] or p["out-of-frame"] or p["occluded"])
            and min(b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]) >= 20)


def test_keys():
    """Çapraz test için ayrılmış görüntüler (data/mtsd/test_kesitler): eğitim seçimine girmez."""
    return {p.stem.rsplit("_", 1)[0] for p in (MTSD / "test_kesitler").glob("*/*/*.png")}


def select(cap):
    per_img, skip = {}, test_keys()
    for f in os.listdir(ANN):
        if f[:-5] in skip:
            continue
        d = json.load(open(ANN / f, encoding="utf-8"))
        c = collections.Counter(MTSD_TO_OURS[o["label"]] for o in d["objects"] if usable(o))
        if c:
            per_img[f[:-5]] = c
    got, chosen = collections.Counter(), []
    while True:
        best, bv = None, 0
        for k, c in per_img.items():
            v = sum(min(n, cap - got[cl]) for cl, n in c.items() if got[cl] < cap)
            if v > bv:
                best, bv = k, v
        if not best:
            break
        for cl, n in per_img.pop(best).items():
            got[cl] += n
        chosen.append(best)
    return chosen, got


class RangeFile:
    """zipfile'ın içindekiler listesini okuyabilmesi için HTTP üzerinden seek/read (blok önbellekli)."""
    BLOCK = 1 << 20

    def __init__(self, url):
        self.url, self.pos, self.cache = url, 0, {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a = i * self.BLOCK
            self.cache[i] = get_range(self.url, a, min(a + self.BLOCK, self.size) - 1)
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.size:
            i, o = divmod(self.pos, self.BLOCK)
            chunk = self._block(i)[o:o + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)


def get_range(url, a, b, tries=5):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"HTTP {r.status}")
                return r.read()
        except Exception:  # noqa: BLE001
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def fetch_member(url, info):
    """Tek bir zip üyesini indirip açar: yerel başlık + veri tek istekte."""
    a = info.header_offset
    raw = get_range(url, a, a + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size)
    sig, *_ = struct.unpack("<I", raw[:4])
    if sig != 0x04034B50:
        raise IOError("yerel başlık bulunamadı")
    nlen, elen = struct.unpack("<HH", raw[26:30])
    data = raw[30 + nlen + elen:30 + nlen + elen + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise IOError(f"desteklenmeyen sıkıştırma {info.compress_type}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise IOError("CRC uyuşmuyor")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    urls = dict(line.split("=", 1) for line in os.environ["MTSD_URLS"].strip().splitlines() if "=" in line)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    sel_path = MTSD / f"secilen_cap{args.cap}.json"
    if sel_path.exists():
        chosen = json.loads(sel_path.read_text(encoding="utf-8"))["goruntuler"]
    else:
        chosen, got = select(args.cap)
        sel_path.write_text(json.dumps({"goruntuler": chosen, "sinif_basina": dict(got)}, ensure_ascii=False,
                                       indent=0), encoding="utf-8")
    want = {k for k in chosen if not (IMG_DIR / f"{k}.jpg").exists()}
    print(f"seçilen {len(chosen)} görüntü, indirilecek {len(want)}", flush=True)

    jobs = []
    for name, url in urls.items():
        z = zipfile.ZipFile(RangeFile(url))
        n = 0
        for info in z.infolist():
            key = Path(info.filename).stem
            if key in want and info.filename.endswith(".jpg"):
                jobs.append((url, info, key))
                want.discard(key)
                n += 1
        print(f"{name}: {len(z.infolist())} dosya, {n} tanesi seçili", flush=True)
    if want:
        print(f"UYARI: {len(want)} görüntü hiçbir zip'te bulunamadı", flush=True)

    done, failed, nbytes, t0 = 0, 0, 0, time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch_member, url, info): key for url, info, key in jobs}
        for f in as_completed(futs):
            key = futs[f]
            try:
                data = f.result()
                (IMG_DIR / f"{key}.jpg").write_bytes(data)
                nbytes += len(data)
                done += 1
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"hata {key}: {e}", flush=True)
            if (done + failed) % 200 == 0:
                el = time.time() - t0
                print(f"{done + failed}/{len(jobs)}  {nbytes / 2**30:.2f} GB  {nbytes / 2**20 / el:.1f} MB/sn", flush=True)
    print(f"bitti: {done} indirildi, {failed} hata, {nbytes / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
