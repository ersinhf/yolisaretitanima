"""YolIsaretiTanima.exe - başlatıcı.

Yalnızca standart kütüphaneyi kullanır (exe küçük kalsın diye). Yaptıkları:
  1. Proje klasörünü bulur (exe'nin bulunduğu klasör)
  2. Python ortamını ve gerekli paketleri kontrol eder
  3. Eksik varsa kullanıcıya sorup kurar (NVIDIA GPU varsa CUDA'lı PyTorch)
  4. Masaüstü uygulamasını (desktop/app_gui.py) başlatır

Python ortamı, Windows'un uzun yol sınırına takılmamak için kısa bir yolda tutulur:
  %LOCALAPPDATA%\\YolIsaretiTanima\\venv   (daha önce kurulmuş C:\\Users\\<ad>\\.venvs\\yol-isareti de kullanılır)
"""
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk

APP = "Yol İşareti Tanıma"
NO_WINDOW = 0x08000000  # CREATE_NO_WINDOW: alt süreçler için konsol penceresi açma
PACKAGES = [  # (import adı, pip adı)
    ("torch", "torch"), ("torchvision", "torchvision"), ("ultralytics", "ultralytics"), ("lap", "lap"),
    ("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "pillow"), ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
]
TORCH_CUDA = "https://download.pytorch.org/whl/cu128"
TORCH_CPU = "https://download.pytorch.org/whl/cpu"
PROGRESS_RE = re.compile(r"^Progress (\d+) of (\d+)$")     # pip --progress-bar raw çıktısı


def fmt_bytes(n):
    return (f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB").replace(".", ",")


def fmt_eta(sec):
    if sec < 60:
        return f"{int(sec)} sn"
    return f"{int(sec // 60)} dk {int(sec % 60):02d} sn" if sec < 3600 else f"{int(sec // 3600)} sa {int(sec % 3600 // 60)} dk"


class StepProgress:
    """Bir kurulum adımının ilerlemesi: pip'in 'Progress <indirilen> of <toplam>' satırlarından.

    pip her dosyayı ayrı indirir; toplam indirme boyutu önceden bilinmediği için adımın beklenen
    boyutu (tahmin) kullanılır, gerçek toplam bunu aşarsa tahmin büyütülür. İndirme bitince
    ("Installing collected packages") adım %90'dan devam eder: kurulum da birkaç dakika sürebilir."""

    def __init__(self, expected_bytes):
        self.expected = expected_bytes
        self.done = 0               # biten dosyaların toplamı
        self.cur = self.cur_total = 0
        self.installing = False
        self.t0 = time.time()

    def feed(self, line):
        m = PROGRESS_RE.match(line)
        if m:
            cur, total = int(m.group(1)), int(m.group(2))
            if cur < self.cur or total != self.cur_total:      # yeni dosya başladı
                self.done += self.cur_total if self.cur >= self.cur_total else self.cur
                self.cur_total = total
            self.cur = cur
            return True
        if line.startswith("Installing collected packages"):
            self.installing = True
        return False

    def fraction(self):
        if self.installing:
            return 0.9
        got = self.done + self.cur
        self.expected = max(self.expected, got * 1.05)
        return min(0.88, 0.88 * got / self.expected)

    def detail(self, name):
        if self.installing:
            return f"{name}: paketler kuruluyor (birkaç dakika sürebilir)…"
        got = self.done + self.cur
        if got == 0:
            return f"{name}: indirme hazırlanıyor…"
        rate = got / max(time.time() - self.t0, 1e-6)
        left = max(self.expected - got, 0)
        speed = f"{rate / 1e6:.1f}".replace(".", ",")
        return (f"{name}: {fmt_bytes(got)} / ~{fmt_bytes(self.expected)} · {speed} MB/sn"
                + (f" · ~{fmt_eta(left / rate)} kaldı" if rate > 0 and left > rate else ""))


def project_root():
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    for cand in (here, here.parent):
        if (cand / "desktop" / "app_gui.py").exists() and (cand / "src" / "pipeline.py").exists():
            return cand
    return None


def venv_candidates():
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    env = os.environ.get("YOLISARETI_VENV")
    c = [Path(env)] if env else []
    c += [Path.home() / ".venvs" / "yol-isareti", local / "YolIsaretiTanima" / "venv"]
    return c


def venv_python(v, windowed=False):
    return v / "Scripts" / ("pythonw.exe" if windowed else "python.exe")


CHECK_CODE = r"""
import importlib, json
out = {}
for mod in %s:
    try:
        m = importlib.import_module(mod)
        out[mod] = getattr(m, "__version__", "?")
    except Exception as e:
        out[mod] = None
try:
    import torch
    out["_cuda"] = torch.cuda.is_available()
    out["_gpu"] = torch.cuda.get_device_name(0) if out["_cuda"] else None
except Exception:
    out["_cuda"] = False
print(json.dumps(out))
""" % repr([m for m, _ in PACKAGES])


def check_env(py):
    try:
        r = subprocess.run([str(py), "-c", CHECK_CODE], capture_output=True, text=True,
                           timeout=180, creationflags=NO_WINDOW)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return None


def find_base_python():
    """Sanal ortam oluşturmak için sistemdeki Python 3.10+ yorumlayıcısını bulur."""
    tries = [["py", "-3.12"], ["py", "-3.11"], ["py", "-3.10"], ["py", "-3"], ["python"]]
    for cmd in tries:
        exe = shutil.which(cmd[0])
        if not exe or "WindowsApps" in exe:   # Microsoft Store yönlendiricisi
            continue
        try:
            r = subprocess.run(cmd + ["-c", "import sys; print(sys.version_info[:2] >= (3, 10), sys.executable)"],
                               capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW)
            ok, path = r.stdout.strip().split(" ", 1)
            if ok == "True":
                return path
        except Exception:  # noqa: BLE001
            continue
    return None


def has_nvidia_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
        return "GPU" in r.stdout
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
class Launcher:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title(APP)
        self.root.geometry("680x460")
        self.root.resizable(False, False)
        ico = Path(sys._MEIPASS) / "simge.ico" if getattr(sys, "frozen", False) else Path(__file__).parent / "simge.ico"
        if ico.exists():
            try:
                self.root.iconbitmap(str(ico))
            except tk.TclError:
                pass
        self.q = queue.Queue()
        frm = ttk.Frame(self.root, padding=16)
        frm.pack(fill="both", expand=True)
        ttk.Label(frm, text=APP, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        self.msg = ttk.Label(frm, text="Sistem kontrol ediliyor…", font=("Segoe UI", 10), wraplength=600)
        self.msg.pack(anchor="w", pady=(4, 8))
        self.bar = ttk.Progressbar(frm, mode="indeterminate", maximum=100)
        self.bar.pack(fill="x")
        self.bar.start(12)
        row = ttk.Frame(frm)
        row.pack(fill="x", pady=(4, 0))
        self.detail = ttk.Label(row, text="", font=("Segoe UI", 9), foreground="#555")
        self.detail.pack(side="left")
        self.pct = ttk.Label(row, text="", font=("Segoe UI", 9, "bold"))
        self.pct.pack(side="right")
        self.log = tk.Text(frm, height=12, font=("Consolas", 9), relief="flat", bg="#f4f4f4")
        self.log.pack(fill="both", expand=True, pady=(10, 0))
        self.log.tag_configure("ok", foreground="#008a17")
        self.log.tag_configure("bad", foreground="#c62828")
        self.root.after(50, self.poll)
        threading.Thread(target=self.run, daemon=True).start()

    # -- arayüz kuyruğu --
    def say(self, text, tag=None):
        self.q.put(("log", text, tag))

    def poll(self):
        try:
            while True:
                kind, *a = self.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", a[0] + "\n", a[1])
                    self.log.see("end")
                elif kind == "msg":
                    self.msg.config(text=a[0])
                elif kind == "prog":                      # (yüzde, ayrıntı)
                    if str(self.bar["mode"]) != "determinate":
                        self.bar.stop()
                        self.bar.config(mode="determinate")
                    self.bar["value"] = a[0]
                    self.pct.config(text=f"%{a[0]:.0f}")
                    self.detail.config(text=a[1])
                elif kind == "ask":
                    a[1].append(messagebox.askyesno(APP, a[0], parent=self.root))
                    a[2].set()
                elif kind == "error":
                    self.bar.stop()
                    self.msg.config(text="Başlatılamadı.")
                    if a[1]:
                        if messagebox.askyesno(APP, a[0] + "\n\nİndirme sayfası açılsın mı?"):
                            webbrowser.open(a[1])
                    else:
                        messagebox.showerror(APP, a[0])
                elif kind == "quit":
                    self.root.after(a[0], self.root.destroy)
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def ask(self, question):
        ans, evt = [], threading.Event()
        self.q.put(("ask", question, ans, evt))
        evt.wait()
        return ans[0]

    # -- ana akış (arka plan iş parçacığı) --
    def run(self):
        root = project_root()
        if root is None:
            self.q.put(("error", "Proje dosyaları bulunamadı.\nExe dosyası, proje klasörünün "
                                 "(src, desktop, models klasörlerinin bulunduğu yer) içinde olmalı.", None))
            return
        self.say(f"Proje klasörü: {root}")
        models = root / "models"
        if not (models / "yolo_1cls.pt").exists() or not any(
                (models / f"{m}.pt").exists() for m in ("resnet18", "cnn", "cnn_clahe", "resnet18_clahe")):
            self.say("✘ Eğitilmiş model dosyaları eksik (models/ klasörü)", "bad")
            self.q.put(("error", "models/ klasöründe eğitilmiş model dosyaları bulunamadı.\n"
                                 "Proje klasörünü models/ klasörüyle birlikte kopyaladığınızdan emin olun.", None))
            return
        self.say("✔ Model dosyaları mevcut", "ok")

        venv = None
        for v in venv_candidates():
            py = venv_python(v)
            if not py.exists():
                continue
            self.q.put(("msg", "Paketler kontrol ediliyor…"))
            self.say(f"Python ortamı bulundu: {v}")
            info = check_env(py)
            if info is None:
                self.say("  ortam bozuk görünüyor, atlanıyor", "bad")
                continue
            missing = [pip for mod, pip in PACKAGES if not info.get(mod)]
            for mod, pip in PACKAGES:
                self.say(f"  {'✔' if info.get(mod) else '✘'} {pip:14s} {info.get(mod) or 'yok'}",
                         "ok" if info.get(mod) else "bad")
            self.say(f"  {'✔ GPU: ' + info['_gpu'] if info.get('_cuda') else '! GPU yok, CPU kullanılacak'}",
                     "ok" if info.get("_cuda") else None)
            venv = v
            if not missing:
                return self.launch(root, v)
            self.say(f"Eksik paketler: {', '.join(missing)}", "bad")
            break

        # Kurulum gerekli
        if venv is None:
            venv = venv_candidates()[-1]
        gpu = has_nvidia_gpu()
        size = "yaklaşık 3-4 GB" if gpu else "yaklaşık 1 GB"
        if not self.ask(f"Gerekli Python paketleri kurulacak ({size} indirme, internet bağlantısı gerekli).\n\n"
                        f"Konum: {venv}\nPyTorch: {'CUDA (NVIDIA GPU bulundu)' if gpu else 'CPU'}\n\n"
                        "Devam edilsin mi?"):
            self.q.put(("quit", 0))
            return
        if not venv_python(venv).exists():
            base = find_base_python()
            if base is None:
                self.q.put(("error", "Bilgisayarda Python 3.10 veya üstü bulunamadı.\n"
                                     "python.org'dan Python'u kurun (kurulumda 'Add python.exe to PATH' "
                                     "kutusunu işaretleyin), sonra bu programı yeniden açın.",
                            "https://www.python.org/downloads/"))
                return
            self.q.put(("msg", "Python ortamı oluşturuluyor…"))
            self.q.put(("prog", 0, "Sanal ortam oluşturuluyor…"))
            self.say(f"Sanal ortam oluşturuluyor: {venv}  (taban: {base})")
            venv.parent.mkdir(parents=True, exist_ok=True)
            if not self.sh([base, "-m", "venv", str(venv)]):
                return
        py = str(venv_python(venv))
        raw = ["--progress-bar", "raw"]        # pip 24.1+ (1. adımda güncelleniyor): satır satır ilerleme
        # (etiket, komut, toplam çubuktaki payı %, beklenen indirme boyutu)
        steps = [
            ("pip güncelleniyor", [py, "-m", "pip", "install", "--upgrade", "pip"], 3, 2e6),
            ("PyTorch kuruluyor (en uzun adım)", [py, "-m", "pip", "install", "torch", "torchvision",
                                                  "--index-url", TORCH_CUDA if gpu else TORCH_CPU, *raw],
             72 if gpu else 55, 3.3e9 if gpu else 3.5e8),
            ("Diğer paketler kuruluyor", [py, "-m", "pip", "install", "-r", str(root / "requirements.txt"), *raw],
             25 if gpu else 42, 2.5e8),
        ]
        base_pct = 0.0
        for i, (label, cmd, weight, expected) in enumerate(steps, 1):
            self.q.put(("msg", f"Adım {i}/{len(steps)}: {label}…"))
            self.say(f"--- {label}")
            sp = StepProgress(expected)
            name = label.split(" (")[0].replace(" kuruluyor", "").replace(" güncelleniyor", "")
            last = [0.0]

            def on_line(line, sp=sp, base=base_pct, weight=weight, name=name):
                handled = sp.feed(line)
                now = time.time()
                if now - last[0] > 0.25 or not handled:     # arayüzü saniyede en fazla 4 kez güncelle
                    last[0] = now
                    self.q.put(("prog", base + weight * sp.fraction(), sp.detail(name)))
                return handled
            self.q.put(("prog", base_pct, sp.detail(name)))
            if not self.sh(cmd, on_line):
                return
            base_pct += weight
            self.q.put(("prog", base_pct, f"{name}: tamam"))
        info = check_env(venv_python(venv))
        if not info or any(not info.get(m) for m, _ in PACKAGES):
            self.q.put(("error", "Kurulum tamamlandı ama bazı paketler yüklenemedi. Ayrıntılar pencerede.", None))
            return
        self.say("✔ Kurulum tamamlandı", "ok")
        self.q.put(("prog", 100, "Kurulum tamamlandı"))
        self.launch(root, venv)

    def sh(self, cmd, on_line=None):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        for line in p.stdout:
            line = line.rstrip()
            if on_line and on_line(line.strip()):          # ilerleme satırı: günlüğe yazılmaz
                continue
            if line and not line.startswith("  ━"):
                self.say(line[:160])
        if p.wait() != 0:
            self.q.put(("error", f"Komut başarısız oldu:\n{' '.join(cmd[:4])} …\n\nAyrıntılar pencerede.", None))
            return False
        return True

    def launch(self, root, venv):
        self.q.put(("msg", "Uygulama başlatılıyor…"))
        self.say("Uygulama başlatılıyor…")
        pyw = venv_python(venv, windowed=True)
        if not pyw.exists():
            pyw = venv_python(venv)
        log = root / "kayitlar" / "uygulama_gunlugu.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            subprocess.Popen([str(pyw), str(root / "desktop" / "app_gui.py")], cwd=str(root),
                             stdout=f, stderr=f, creationflags=NO_WINDOW,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.q.put(("quit", 1500))


if __name__ == "__main__":
    Launcher().root.mainloop()
