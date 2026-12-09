"""Yol İşareti Tanıma - masaüstü uygulaması.

Fotoğraf, klasör, video ve kamera taraması; video oynatıcı (duraklat / devam / istenen yere
atla); her levhanın ekran görüntüsü galerisi; levha takibiyle doğru adet sayımı; yanlış tespit
geri bildirimi; tüm sonuçların kaydı ve CSV dışa aktarımı; sistem/paket kontrolü.

Genellikle YolIsaretiTanima.exe tarafından başlatılır, doğrudan da çalışır:
    python desktop/app_gui.py
"""
import importlib
import os
import platform
import queue
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from storage import Store  # noqa: E402

APP_NAME = "Yol İşareti Tanıma"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".webp", ".tif", ".tiff"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
CLASSIFIERS = {   # sıra = öncelik; ilk bulunan varsayılan olur
    "resnet18_ret_tr": "ResNet18 + Türk levhaları ve ışıklar, 166 sınıf (önerilen)",
    "resnet18_ret": "ResNet18 + yanlış tespit reddi, 45 sınıf (temkinli)",
    "resnet18": "ResNet18 (eski)",
    "resnet18_clahe": "ResNet18 + CLAHE (eski)",
    "cnn_clahe": "CNN + CLAHE (eski)",
    "cnn": "CNN (eski)",
}
STEPS = {"Her kare": 1, "Her 2. kare (2× hızlı)": 2, "Her 3. kare (3× hızlı)": 3}
REQUIRED_MODELS = ["yolo_1cls.pt"]
THUMB = 88
# Arayüz renkleri: sıcak gri zemin, beyaz yüzey, tek vurgu (karayolu levhası mavisi)
PALETTE = {
    "bg": "#f3f2ef", "surface": "#ffffff", "hover": "#f7f6f3",
    "line": "#d9d6cf", "line2": "#e6e3dd", "line_dark": "#b9b5ac",
    "text": "#1f1e1c", "muted": "#6b6862", "faint": "#a4a09a",
    "accent": "#1f4f8f", "accent_dark": "#173c6e", "sel": "#dfe7f2", "track": "#d3dce8",
    "stage": "#161616", "ok": "#2e7d32", "bad": "#b3261e",
}


# --------------------------------------------------------------------------- #
# Türkçe karakterli yollar için güvenli okuma/yazma
# (cv2.imread/imwrite Windows'ta ASCII dışı yollarda sessizce başarısız olur)
# --------------------------------------------------------------------------- #
def imread(path):
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img):
    import cv2
    ext = Path(path).suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if ok:
        buf.tofile(str(path))
    return ok


def short(path, n=48):
    s = str(path)
    return s if len(s) <= n else "…" + s[-(n - 1):]


def fmt_time(sec):
    m, s = divmod(max(sec, 0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def open_capture(path):
    """Videoyu mümkünse ekran kartında çözerek açar (AV1/H.264 çözme işlemciden kalkar);
    desteklenmezse normal (yazılımla) açar."""
    import cv2
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG,
                               [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY])
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return cap
            cap.release()
    except Exception:  # noqa: BLE001
        pass
    return cv2.VideoCapture(path)


def thumb(rgb, size=THUMB):
    """Kesiti kare bir küçük resme sığdırır (en-boy oranı korunur, kenarlar koyu)."""
    import cv2
    h, w = rgb.shape[:2]
    s = size / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))),
                       interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.full((size, size, 3), 30, np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


# --------------------------------------------------------------------------- #
class Gallery(ttk.Frame):
    """Kaydırılabilir levha galerisi: her öğe küçük resim + ad + zaman."""

    def __init__(self, master, on_click, on_wrong, on_label, k=1.0):
        super().__init__(master)
        self.on_click, self.on_wrong, self.on_label = on_click, on_wrong, on_label
        P = PALETTE
        self.cv = tk.Canvas(self, highlightthickness=0, bg=P["bg"], height=int(230 * k))
        sb = ttk.Scrollbar(self, orient="vertical", command=self._scrollbar)
        self.inner = tk.Frame(self.cv, bg=P["bg"])
        self.inner.bind("<Configure>", lambda e: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.win = self.cv.create_window((0, 0), window=self.inner, anchor="nw")
        self.cv.configure(yscrollcommand=sb.set)
        self.cv.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.cv.bind("<Configure>", lambda e: self.relayout())
        self.cv.bind_all("<MouseWheel>", self._wheel, add="+")
        self.items = {}          # key -> (frame, label_img, label_txt, photo)
        self.order = []
        self.menu = tk.Menu(self, tearoff=0)
        self.k = k
        self._fit_pending = False
        # Otomatik kaydırma: yeni levha eklenince galeri en alta iner. Kullanıcı eski bir levhaya
        # bakmak için yukarı kaydırırsa durur, en alta geri dönünce yeniden başlar.
        self.follow = True
        self._to_end = False

    def _at_end(self):
        return self.cv.yview()[1] >= 0.999

    def _scrollbar(self, *args):
        self.cv.yview(*args)
        self.follow = self._at_end()

    def _wheel(self, e):
        w = e.widget
        while w is not None:
            if w is self.cv:
                self.cv.yview_scroll(int(-e.delta / 120), "units")
                self.follow = self._at_end()
                return
            w = getattr(w, "master", None)

    def clear(self):
        for f, *_ in self.items.values():
            f.destroy()
        self.items.clear()
        self.order.clear()
        self.follow = True
        self.cv.yview_moveto(0.0)
        self.relayout()

    def upsert(self, key, rgb, title, sub):
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        if key in self.items:
            f, li, lt, _ = self.items[key]
            li.configure(image=photo)
            lt[0].configure(text=title)
            lt[1].configure(text=sub)
            self.items[key] = (f, li, lt, photo)
            return
        P = PALETTE
        f = tk.Frame(self.inner, bg=P["surface"], highlightthickness=1, highlightbackground=P["line"],
                     cursor="hand2")
        li = tk.Label(f, image=photo, bg=P["surface"])
        li.pack(padx=6, pady=(6, 4))
        wrap = THUMB + 14
        t1 = tk.Label(f, text=title, bg=P["surface"], fg=P["text"], font=("Segoe UI", 8, "bold"),
                      wraplength=wrap, justify="center")
        t2 = tk.Label(f, text=sub, bg=P["surface"], fg=P["muted"], font=("Segoe UI", 8))
        t1.pack(padx=4)
        t2.pack(padx=4, pady=(0, 6))
        lt = (t1, t2)

        def hover(on, f=f):
            f.configure(highlightbackground=P["line_dark"] if on else P["line"])
        for w in (f, li, t1, t2):
            w.bind("<Button-1>", lambda e, k=key: self.on_click(k))
            w.bind("<Button-3>", lambda e, k=key: self._popup(e, k))
            w.bind("<Enter>", lambda e: hover(True))
            w.bind("<Leave>", lambda e: hover(False))
        self.items[key] = (f, li, lt, photo)
        self.order.append(key)
        self._to_end = self._to_end or self.follow
        self.relayout()

    def remove(self, key):
        if key in self.items:
            self.items.pop(key)[0].destroy()
            self.order.remove(key)
            self.relayout()

    def relayout(self):
        width = max(self.cv.winfo_width(), 100)
        cell = THUMB + int(30 * self.k)
        cols = max(1, width // cell)
        # Eşit genişlikte sütunlar: kartlar satırı boşluk bırakmadan doldurur
        for c in range(max(cols, self.inner.grid_size()[0])):
            self.inner.grid_columnconfigure(c, weight=1 if c < cols else 0, uniform="kart" if c < cols else "")
        for i, key in enumerate(self.order):
            self.items[key][0].grid(row=i // cols, column=i % cols, padx=(0, 6), pady=(0, 6), sticky="nsew")
        if not self.order:                   # Tk, son kart da gidince çerçeveyi küçültmüyor
            self.inner.configure(height=1)
        self.cv.itemconfigure(self.win, width=width)
        if not self._fit_pending:            # boyutlar ancak bekleyen düzen işlerinden sonra kesinleşir
            self._fit_pending = True
            self.after_idle(self._fit_view)

    def _fit_view(self):
        """Kaydırma alanını içeriğe göre yeniden kurar. Galeri aşağı kaydırılmışken kartlar
        kaldırılınca (ör. 'Tanınmayan levhaları da göster' kapatılınca) görünüm boş alanda
        kalıyor, kalan kartlar ekran dışında kalıp tümü yok olmuş gibi görünüyordu."""
        self._fit_pending = False
        self.inner.update_idletasks()        # aynı anda gelen kartların yerleşimi bitsin
        h = max(self.inner.winfo_reqheight(), 1)
        self.cv.configure(scrollregion=(0, 0, max(self.cv.winfo_width(), 100), h))
        view = self.cv.winfo_height()
        if self._to_end:                     # yeni kart eklendi ve kullanıcı yukarıda gezinmiyor
            self._to_end = False
            self.cv.yview_moveto(1.0)
        elif self.cv.canvasy(0) + view > h:
            self.cv.yview_moveto(max(0.0, (h - view) / h))

    def _popup(self, e, key):
        self.menu.delete(0, "end")
        self.menu.add_command(label="Bu ana git", command=lambda: self.on_click(key))
        self.menu.add_command(label="Levhayı etiketle…", command=lambda: self.on_label(key))
        self.menu.add_command(label="Yanlış tespit olarak işaretle", command=lambda: self.on_wrong(key))
        self.menu.tk_popup(e.x_root, e.y_root)


# --------------------------------------------------------------------------- #
class App:
    def __init__(self, root):
        self.root = root
        self.ui_q = queue.Queue()
        self.job_q = queue.Queue()
        self.stop_evt = threading.Event()
        self.save_req = False        # yalnızca 'Bitir ve kaydet' ile True: çıktı videosu ve kayıtlar yazılır
        self.busy = False
        self.ready = False
        self.rec = None
        self.rec_name = None
        self.canvas_size = (900, 560)
        self.photo = None
        self.store = Store(ROOT / "kayitlar")
        # Oynatıcı denetimi: ana iş parçacığı yazar, işçi okur (yalnızca basit değerler)
        self.ctrl = {"paused": False, "seek": None, "step": 1}
        self.session = None          # o anki tarama: tür, kaynak, izler, tarama no
        self.dragging = False
        self.thr = {"det": 0.25, "min": 0.30}
        self.show_unknown = False    # "Tanınmayan levha" izleri varsayılan olarak gizli

        root.title(APP_NAME)
        self.k = max(1.0, root.winfo_fpixels("1i") / 96)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(int(1240 * self.k), int(sw * 0.94)), min(int(800 * self.k), int(sh * 0.9))
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 3)}")
        root.minsize(int(960 * self.k), int(600 * self.k))
        ico = Path(__file__).resolve().parent / "simge.ico"
        if ico.exists():
            try:
                root.iconbitmap(str(ico))
            except tk.TclError:
                pass
        self._style()
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<space>", lambda e: self.toggle_pause() if self.player_on else None)
        root.bind("<Left>", lambda e: self.jump(-5) if self.player_on else None)
        root.bind("<Right>", lambda e: self.jump(5) if self.player_on else None)

        threading.Thread(target=self.worker, daemon=True).start()
        self.set_busy(True, stoppable=False)
        self.job_q.put(("load", self.default_classifier()))
        self.root.after(50, self.poll)
        self.refresh_history()

    # ------------------------------------------------------------------ UI --
    def _style(self):
        """Sade, düz bir tema: sıcak gri zemin, beyaz yüzeyler, ince çizgiler ve tek vurgu rengi
        (karayolu yön levhalarının mavisi). Gölge, degrade ve simge yok."""
        P = PALETTE
        k = self.k
        st = ttk.Style()
        st.theme_use("clam")
        base, semi = ("Segoe UI", 10), ("Segoe UI", 10, "bold")
        self.root.configure(bg=P["bg"])
        for pat, val in (("*Toplevel.background", P["bg"]), ("*Label.background", P["bg"]), ("*Menu.font", base),
                         ("*Menu.background", P["surface"]), ("*Menu.foreground", P["text"]),
                         ("*Menu.activeBackground", P["sel"]), ("*Menu.activeForeground", P["text"]),
                         ("*Menu.relief", "flat"), ("*Menu.borderWidth", 1),
                         ("*TCombobox*Listbox.background", P["surface"]),
                         ("*TCombobox*Listbox.selectBackground", P["sel"]),
                         ("*TCombobox*Listbox.selectForeground", P["text"]),
                         ("*TCombobox*Listbox.font", base)):
            self.root.option_add(pat, val)

        st.configure(".", background=P["bg"], foreground=P["text"], font=base, bordercolor=P["line"],
                     lightcolor=P["bg"], darkcolor=P["bg"], troughcolor=P["line2"], focuscolor=P["accent"],
                     selectbackground=P["sel"], selectforeground=P["text"], insertcolor=P["text"])
        st.configure("TFrame", background=P["bg"])
        st.configure("Surface.TFrame", background=P["surface"])
        st.configure("Header.TFrame", background=P["surface"])
        st.configure("Rule.TFrame", background=P["line"])
        st.configure("TLabel", background=P["bg"], foreground=P["text"])
        st.configure("Muted.TLabel", foreground=P["muted"])
        st.configure("Header.TLabel", background=P["surface"], foreground=P["muted"])
        st.configure("Brand.TLabel", background=P["surface"], foreground=P["text"], font=("Segoe UI", 11, "bold"))
        st.configure("Title.TLabel", font=("Segoe UI", 11, "bold"))
        st.configure("Hint.TLabel", foreground=P["muted"], font=("Segoe UI", 9))
        st.configure("Status.TLabel", foreground=P["muted"])

        btn = dict(background=P["surface"], foreground=P["text"], bordercolor=P["line"], lightcolor=P["surface"],
                   darkcolor=P["surface"], relief="solid", borderwidth=1, focusthickness=0, width=0,
                   padding=(int(12 * k), int(5 * k)), font=base)
        st.configure("TButton", **btn)
        st.map("TButton",
               background=[("disabled", P["bg"]), ("pressed", P["line2"]), ("active", P["hover"])],
               foreground=[("disabled", P["faint"])],
               bordercolor=[("disabled", P["line2"]), ("active", P["line_dark"])],
               lightcolor=[("pressed", P["line2"]), ("active", P["hover"])],
               darkcolor=[("pressed", P["line2"]), ("active", P["hover"])])
        st.configure("Big.TButton", padding=(int(14 * k), int(6 * k)))
        st.configure("Accent.TButton", background=P["accent"], foreground="#ffffff", bordercolor=P["accent"],
                     lightcolor=P["accent"], darkcolor=P["accent"], font=semi, padding=(int(14 * k), int(6 * k)))
        st.map("Accent.TButton",
               background=[("disabled", P["bg"]), ("pressed", P["accent_dark"]), ("active", P["accent_dark"])],
               foreground=[("disabled", P["faint"])],
               bordercolor=[("disabled", P["line2"]), ("active", P["accent_dark"])],
               lightcolor=[("disabled", P["bg"]), ("active", P["accent_dark"])],
               darkcolor=[("disabled", P["bg"]), ("active", P["accent_dark"])])

        st.configure("TCheckbutton", background=P["bg"], foreground=P["text"], indicatorbackground=P["surface"],
                     indicatorforeground=P["accent"], indicatormargin=(0, 0, int(6 * k), 0), focusthickness=0,
                     indicatorsize=int(13 * k), upperbordercolor=P["line_dark"], lowerbordercolor=P["line_dark"])
        st.map("TCheckbutton", background=[("active", P["bg"])],
               indicatorbackground=[("selected", P["accent"]), ("active", P["hover"])],
               indicatorforeground=[("selected", "#ffffff")])
        st.configure("TCombobox", fieldbackground=P["surface"], background=P["surface"], bordercolor=P["line"],
                     lightcolor=P["surface"], darkcolor=P["surface"], arrowcolor=P["muted"],
                     padding=(int(6 * k), int(3 * k)))
        st.map("TCombobox", fieldbackground=[("readonly", P["surface"]), ("disabled", P["bg"])],
               foreground=[("disabled", P["faint"])], bordercolor=[("focus", P["accent"]), ("active", P["line_dark"])],
               selectbackground=[("readonly", P["surface"])], selectforeground=[("readonly", P["text"])])
        # Kaydırıcılar: açık mavi-gri oluk, vurgu renginde tutamak
        st.configure("Horizontal.TScale", background=P["accent"], troughcolor=P["track"], bordercolor=P["track"],
                     lightcolor=P["accent"], darkcolor=P["accent"], sliderthickness=int(14 * k),
                     gripcount=0, sliderlength=int(12 * k), troughrelief="flat")
        st.map("Horizontal.TScale",
               background=[("disabled", P["line2"]), ("active", P["accent_dark"])],
               lightcolor=[("disabled", P["line2"]), ("active", P["accent_dark"])],
               darkcolor=[("disabled", P["line2"]), ("active", P["accent_dark"])],
               bordercolor=[("disabled", P["line2"])])
        st.configure("Horizontal.TProgressbar", background=P["accent"], troughcolor=P["line2"],
                     bordercolor=P["line2"], lightcolor=P["accent"], darkcolor=P["accent"], thickness=int(6 * k))
        st.configure("TScrollbar", background=P["bg"], troughcolor=P["bg"], bordercolor=P["bg"],
                     lightcolor=P["bg"], darkcolor=P["bg"], arrowcolor=P["muted"], gripcount=0)
        st.map("TScrollbar", background=[("active", P["line2"])])
        st.configure("TPanedwindow", background=P["bg"])
        st.configure("Sash", sashthickness=int(6 * k), background=P["bg"], bordercolor=P["bg"],
                     lightcolor=P["bg"], darkcolor=P["bg"], gripcount=0)

        st.configure("TNotebook", background=P["bg"], bordercolor=P["line"], tabmargins=(0, 0, 0, 0),
                     lightcolor=P["bg"], darkcolor=P["bg"])
        st.configure("TNotebook.Tab", background=P["bg"], foreground=P["muted"], bordercolor=P["bg"],
                     lightcolor=P["bg"], darkcolor=P["bg"], padding=(int(14 * k), int(7 * k)), font=base,
                     focuscolor=P["bg"])
        st.map("TNotebook.Tab",
               background=[("selected", P["surface"]), ("active", P["hover"])],
               foreground=[("selected", P["text"])],
               bordercolor=[("selected", P["line"])],
               lightcolor=[("selected", P["accent"])],
               font=[("selected", semi)],
               expand=[("selected", (0, 0, 0, 0))])

        st.configure("Treeview", background=P["surface"], fieldbackground=P["surface"], foreground=P["text"],
                     bordercolor=P["line"], lightcolor=P["surface"], darkcolor=P["surface"],
                     rowheight=int(26 * k), font=base)
        st.map("Treeview", background=[("selected", P["sel"])], foreground=[("selected", P["text"])])
        st.configure("Treeview.Heading", background=P["bg"], foreground=P["muted"], font=("Segoe UI", 9, "bold"),
                     bordercolor=P["line"], lightcolor=P["bg"], darkcolor=P["bg"], relief="flat",
                     padding=(int(6 * k), int(4 * k)))
        st.map("Treeview.Heading", background=[("active", P["hover"])])

    def _build(self):
        k = self.k
        head = ttk.Frame(self.root, style="Header.TFrame", padding=(int(14 * k), int(10 * k), int(14 * k), int(10 * k)))
        head.pack(fill="x")
        ttk.Label(head, text=APP_NAME, style="Brand.TLabel").pack(side="left", padx=(0, int(18 * k)))
        self.btns = []
        for text, cmd in (("Fotoğraf aç", self.open_photos), ("Klasör tara", self.open_folder),
                          ("Video aç", self.open_video), ("Kamera", self.open_camera)):
            b = ttk.Button(head, text=text, command=cmd, style="Big.TButton")
            b.pack(side="left", padx=(0, int(6 * k)))
            self.btns.append(b)
        self.stop_btn = ttk.Button(head, text="Bitir ve kaydet", command=self.stop, style="Accent.TButton",
                                   state="disabled")
        self.stop_btn.pack(side="right")
        ttk.Frame(self.root, style="Rule.TFrame", height=1).pack(fill="x")

        row = ttk.Frame(self.root, padding=(int(14 * k), int(8 * k), int(14 * k), int(2 * k)))
        row.pack(fill="x")
        ttk.Label(row, text="Sınıflandırıcı", style="Muted.TLabel").pack(side="left")
        self.clf_var = tk.StringVar()
        self.clf_box = ttk.Combobox(row, textvariable=self.clf_var, state="readonly", width=44,
                                    values=[CLASSIFIERS[k] for k in self.available_classifiers()])
        self.clf_box.pack(side="left", padx=(int(8 * k), int(24 * k)))
        self.clf_box.bind("<<ComboboxSelected>>", self.on_classifier)
        self.det_var, self.min_var = tk.DoubleVar(value=0.25), tk.DoubleVar(value=0.30)
        for key, label, var, lo in (("det", "Tespit eşiği", self.det_var, 0.05),
                                    ("min", "Gösterim eşiği", self.min_var, 0.0)):
            ttk.Label(row, text=label, style="Muted.TLabel").pack(side="left")
            ttk.Scale(row, from_=lo, to=0.9, variable=var, length=int(110 * k)).pack(side="left", padx=int(6 * k))
            lbl = ttk.Label(row, width=5)
            lbl.pack(side="left", padx=(0, int(18 * k)))

            def on_change(*_, key=key, var=var, lbl=lbl):
                self.thr[key] = round(float(var.get()), 3)
                lbl.config(text=f"{self.thr[key]:.2f}")
            var.trace_add("write", on_change)
            on_change()

        sb = ttk.Frame(self.root, padding=(int(14 * k), int(5 * k), int(14 * k), int(7 * k)))
        sb.pack(fill="x", side="bottom")
        ttk.Frame(self.root, style="Rule.TFrame", height=1).pack(fill="x", side="bottom")
        self.status = ttk.Label(sb, text="Modeller yükleniyor…", style="Status.TLabel")
        self.status.pack(side="left")

        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=int(14 * k), pady=(int(8 * k), int(10 * k)))
        self._build_scan_tab()
        self._build_history_tab()
        self._build_system_tab()

    def _build_scan_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, int(10 * self.k), 0, 0))
        self.nb.add(tab, text="Tarama")
        pw = ttk.PanedWindow(tab, orient="horizontal")
        pw.pack(fill="both", expand=True)

        left = ttk.Frame(pw)
        self.canvas = tk.Canvas(left, bg=PALETTE["stage"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.placeholder = True
        # Oynatıcı denetimleri (yalnızca video/kamera modunda görünür)
        # Üstte tam genişlikte zaman çubuğu, altında düğmeler (dar pencerede de çubuk uzun kalır)
        k = self.k
        self.player = ttk.Frame(left, padding=(0, int(4 * k), 0, 0))
        tl_row = ttk.Frame(self.player)
        tl_row.pack(fill="x")
        ctl_row = ttk.Frame(self.player, padding=(0, int(6 * k), 0, 0))
        ctl_row.pack(fill="x")
        self.pos_var = tk.DoubleVar(value=0)
        self.timeline = ttk.Scale(tl_row, from_=0, to=1, variable=self.pos_var)
        self.timeline.bind("<ButtonPress-1>", lambda e: setattr(self, "dragging", True))
        self.timeline.bind("<ButtonRelease-1>", self.on_timeline_release)
        self.time_lbl = ttk.Label(tl_row, text="00:00.0 / 00:00.0", width=17, anchor="e")
        self.timeline.pack(side="left", fill="x", expand=True)
        self.time_lbl.pack(side="left", padx=(int(10 * k), 0))
        self.back_btn = ttk.Button(ctl_row, text="− 5 sn", width=7, command=lambda: self.jump(-5))
        self.play_btn = ttk.Button(ctl_row, text="Duraklat", width=10, command=self.toggle_pause)
        self.fwd_btn = ttk.Button(ctl_row, text="+ 5 sn", width=7, command=lambda: self.jump(5))
        for w in (self.back_btn, self.play_btn, self.fwd_btn):
            w.pack(side="left", padx=(0, int(6 * k)))
        self.realtime_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctl_row, text="Gerçek hız", variable=self.realtime_var,
                        command=lambda: self.ctrl.__setitem__("realtime", self.realtime_var.get())).pack(side="right")
        self.step_var = tk.StringVar(value=next(iter(STEPS)))
        self.step_box = ttk.Combobox(ctl_row, textvariable=self.step_var, values=list(STEPS),
                                     state="readonly", width=20)
        self.step_box.bind("<<ComboboxSelected>>",
                           lambda e: self.ctrl.__setitem__("step", STEPS[self.step_var.get()]))
        self.step_box.pack(side="right", padx=(0, int(14 * k)))
        self.player_on = False
        self.cap_lbl = ttk.Label(left, text="", padding=(0, 4))
        self.cap_lbl.pack(fill="x", side="bottom")
        pw.add(left, weight=3)

        side = ttk.Frame(pw, padding=(8, 0, 0, 0))
        top = ttk.Frame(side)
        top.pack(fill="x")
        ttk.Label(top, text="Bulunan levhalar", style="Title.TLabel").pack(side="left")
        self.unknown_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Tanınmayan levhaları da göster", variable=self.unknown_var,
                        command=self.on_unknown_toggle).pack(side="right")
        self.summary = ttk.Label(side, text="Bir fotoğraf, klasör veya video açın.", wraplength=int(360 * self.k),
                                 justify="left", padding=(0, 4))
        self.summary.pack(anchor="w", fill="x")
        cols = ("levha", "kategori", "adet", "zaman", "guven")
        self.det_tree = ttk.Treeview(side, columns=cols, show="headings", height=7)
        for c, t, w, anc in (("levha", "Levha", 140, "w"), ("kategori", "Kategori", 95, "w"),
                             ("adet", "Adet", 40, "e"), ("zaman", "İlk an", 52, "e"), ("guven", "Güven", 52, "e")):
            self.det_tree.heading(c, text=t, anchor=anc)
            self.det_tree.column(c, width=int(w * self.k), minwidth=int(w * self.k * 0.8), anchor=anc,
                                 stretch=c == "levha")
        self.det_tree.pack(fill="x")
        hdr = ttk.Frame(side, padding=(0, 8, 0, 2))
        hdr.pack(fill="x")
        ttk.Label(hdr, text="Levha görüntüleri", style="Title.TLabel").pack(side="left")
        self.gallery = Gallery(side, self.on_gallery_click, self.on_gallery_wrong, self.on_gallery_label, self.k)
        self.gallery.pack(fill="both", expand=True)
        row = ttk.Frame(side, padding=(0, 6, 0, 0))
        row.pack(fill="x")
        self.open_out_btn = ttk.Button(row, text="Çıktı dosyasını aç", state="disabled",
                                       command=lambda: self.open_path(self.last_output))
        self.open_out_btn.pack(side="left")
        self.last_output = None
        pw.add(side, weight=2)
        self.root.after(250, lambda: pw.sashpos(0, int(self.root.winfo_width() * 0.57)))

    def _build_history_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, int(10 * self.k), 0, 0))
        self.nb.add(tab, text="Geçmiş ve veriler")
        top = ttk.Frame(tab)
        top.pack(fill="x", pady=(0, 6))
        for text, cmd in (("Ayrıntılar", self.show_details), ("Çıktıyı aç", self.open_selected_output),
                          ("Excel'e aktar (CSV)", self.export), ("Seçiliyi sil", self.delete_selected),
                          ("Kayıt klasörünü aç", lambda: self.open_path(self.store.root))):
            ttk.Button(top, text=text, command=cmd).pack(side="left", padx=(0, 6))
        self.hist_stats = ttk.Label(top)
        self.hist_stats.pack(side="right")
        cols = ("no", "tarih", "tur", "kaynak", "levha", "ozet")
        self.hist = ttk.Treeview(tab, columns=cols, show="headings", selectmode="extended")
        for c, t, w in (("no", "No", 45), ("tarih", "Tarih", 140), ("tur", "Tür", 70),
                        ("kaynak", "Kaynak", 240), ("levha", "Levha", 50), ("ozet", "Bulunan levhalar", 480)):
            anc = "e" if c in ("no", "levha") else "w"
            self.hist.heading(c, text=t, anchor=anc)
            self.hist.column(c, width=int(w * self.k), anchor=anc, stretch=c == "ozet")
        ysb = ttk.Scrollbar(tab, orient="vertical", command=self.hist.yview)
        self.hist.configure(yscrollcommand=ysb.set)
        self.hist.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        self.hist.bind("<Double-1>", lambda e: self.show_details())

    def _build_system_tab(self):
        tab = ttk.Frame(self.nb, padding=(0, int(10 * self.k), 0, 0))
        self.nb.add(tab, text="Sistem kontrolü")
        row = ttk.Frame(tab)
        row.pack(fill="x")
        ttk.Button(row, text="Yeniden kontrol et", command=lambda: self.job_q.put(("syscheck",))).pack(side="left")
        ttk.Button(row, text="Geri bildirimlerle modeli yeniden eğit…", command=self.start_retrain).pack(side="left", padx=8)
        self.sys_text = tk.Text(tab, font=("Consolas", 10), wrap="word", relief="flat", bg=PALETTE["surface"], fg=PALETTE["text"], padx=12, pady=10, highlightthickness=1, highlightbackground=PALETTE["line"], highlightcolor=PALETTE["line"])
        self.sys_text.pack(fill="both", expand=True, pady=(6, 0))
        self.sys_text.tag_configure("ok", foreground=PALETTE["ok"])
        self.sys_text.tag_configure("bad", foreground=PALETTE["bad"])
        self.sys_text.tag_configure("h", font=("Consolas", 10, "bold"))
        self.sys_text.insert("end", "Kontrol ediliyor…")
        self.sys_text.config(state="disabled")

    # ------------------------------------------------------------ yardımcı --
    def available_classifiers(self):
        return [k for k in CLASSIFIERS if (ROOT / "models" / f"{k}.pt").exists()]

    def default_classifier(self):
        av = self.available_classifiers()
        if not av:
            return None
        self.clf_var.set(CLASSIFIERS[av[0]])
        return av[0]

    def set_busy(self, busy, stoppable=True):
        self.busy = busy
        for b in self.btns:
            b.config(state="disabled" if busy else "normal")
        self.clf_box.config(state="disabled" if busy else "readonly")
        self.stop_btn.config(state="normal" if busy and stoppable else "disabled")

    def show_player(self, on, seekable=True):
        self.player_on = on
        if on:
            self.player.pack(fill="x", before=self.cap_lbl, side="bottom")
            for w in (self.back_btn, self.fwd_btn, self.timeline):
                w.state(["!disabled"] if seekable else ["disabled"])
            self.play_btn.config(text="Duraklat")
        else:
            self.player.pack_forget()

    def on_canvas_resize(self, e):
        self.canvas_size = (max(e.width, 50), max(e.height, 50))
        if self.placeholder:
            self.canvas.delete("all")
            self.canvas.create_text(e.width // 2, e.height // 2, fill="#8a8780", justify="center",
                                    font=("Segoe UI", 13),
                                    text="Taramaya başlamak için yukarıdan\nFotoğraf aç, Klasör tara, Video aç "
                                         "veya Kamera'yı seçin.\n\nTüm sonuçlar 'Geçmiş ve veriler' sekmesine kaydedilir.")

    def show_frame(self, rgb_small):
        self.placeholder = False
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb_small))
        self.canvas.delete("all")
        cw, ch = self.canvas_size
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")

    def fit(self, bgr):
        import cv2
        cw, ch = self.canvas_size
        h, w = bgr.shape[:2]
        s = min(cw / w, ch / h)
        small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    @staticmethod
    def open_path(p):
        if p and Path(p).exists():
            os.startfile(str(p))

    def ensure_ready(self):
        if not self.ready:
            messagebox.showinfo(APP_NAME, "Modeller henüz yüklenmedi, lütfen birkaç saniye bekleyin.\n"
                                          "Sorun sürerse 'Sistem kontrolü' sekmesine bakın.")
            return False
        return not self.busy

    # ----------------------------------------------------------- oynatıcı --
    def toggle_pause(self):
        self.ctrl["paused"] = not self.ctrl["paused"]
        self.play_btn.config(text="Devam et" if self.ctrl["paused"] else "Duraklat")

    def jump(self, sec):
        s = self.session
        if not s or s["kind"] != "video":
            return
        self.ctrl["seek"] = max(0, min(s["total"] - 1, int(self.pos_var.get() + sec * s["fps"])))

    def on_timeline_release(self, _):
        self.dragging = False
        if self.session and self.session["kind"] == "video":
            self.ctrl["seek"] = int(self.pos_var.get())

    def on_gallery_click(self, key):
        s = self.session
        if not s:
            return
        tr = s["tracks"].get(key)
        if tr is None:
            return
        if s["kind"] == "video" and self.busy:
            self.ctrl["paused"] = True
            self.play_btn.config(text="Devam et")
            self.ctrl["seek"] = tr.best_frame
        else:
            self.show_crop_window(tr)

    def show_crop_window(self, tr):
        win = tk.Toplevel(self.root)
        win.title(tr.name)
        img = Image.fromarray(thumb(tr.best_crop, int(260 * self.k)))
        ph = ImageTk.PhotoImage(img)
        lbl = tk.Label(win, image=ph)
        lbl.image = ph
        lbl.pack(padx=10, pady=10)
        ttk.Label(win, text=f"{tr.name} · güven %{tr.conf * 100:.0f}", padding=(10, 0, 10, 10)).pack()

    def on_gallery_wrong(self, key):
        s = self.session
        tr = s["tracks"].get(key) if s else None
        if tr is None:
            return
        if not messagebox.askyesno(APP_NAME, f"'{tr.name}' yanlış tespit olarak işaretlensin mi?\n\n"
                                             "Bu levha sayımdan çıkarılır ve görüntüsü, modelin bir sonraki "
                                             "eğitiminde 'levha değil' örneği olarak kullanılmak üzere kaydedilir."):
            return
        tr.wrong = True
        d = ROOT / "data" / "yanlis_tespitler"
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d%H%M%S")
        for i, crop in enumerate(tr.samples or [tr.best_crop]):
            imwrite(d / f"{stamp}{abs(hash(key)) % 10000:04d}_{i}.png", crop[:, :, ::-1])
        self.gallery.remove(key)
        sid = s.get("scan_of", {}).get(key, s.get("scan_id"))
        if sid and key in s.get("iz_names", {}):
            self.store.mark_wrong(sid, s["iz_names"][key])
            self.refresh_history()
        self.render_counts()
        self.status.config(text=f"'{tr.name}' yanlış tespit olarak kaydedildi (data/yanlis_tespitler)")

    def on_gallery_label(self, key):
        """Levhanın doğru adını kullanıcıdan alır; kesitleri yeniden eğitim için saklar."""
        from classes import CLASS_NAMES, REJECT_CLASS
        from tracking import CLASS_TO_CATEGORY
        s = self.session
        tr = s["tracks"].get(key) if s else None
        if tr is None:
            return
        win = tk.Toplevel(self.root)
        win.title("Levhayı etiketle")
        win.transient(self.root)
        win.grab_set()
        img = ImageTk.PhotoImage(Image.fromarray(thumb(tr.best_crop, int(140 * self.k))))
        lbl = tk.Label(win, image=img)
        lbl.image = img
        lbl.grid(row=0, column=0, rowspan=3, padx=10, pady=10, sticky="n")
        ttk.Label(win, text=f"Şu anki tahmin: {tr.name}\nDoğru levhayı seçin:").grid(row=0, column=1, sticky="w", padx=(0, 10), pady=(10, 4))
        q = tk.StringVar()
        ent = ttk.Entry(win, textvariable=q, width=40)
        ent.grid(row=1, column=1, sticky="we", padx=(0, 10))
        lb = tk.Listbox(win, height=16, width=44, exportselection=False)
        lb.grid(row=2, column=1, sticky="nswe", padx=(0, 10), pady=(4, 0))
        choices = [i for i in range(len(CLASS_NAMES)) if i != REJECT_CLASS]

        def refill(*_):
            lb.delete(0, "end")
            t = q.get().lower()
            for i in choices:
                if t in CLASS_NAMES[i].lower():
                    lb.insert("end", CLASS_NAMES[i])
        q.trace_add("write", refill)
        refill()
        ent.focus_set()

        def ok(*_):
            sel = lb.curselection()
            if not sel:
                return
            name = lb.get(sel[0])
            cls = CLASS_NAMES.index(name)
            d = ROOT / "data" / "etiketli_kesitler" / f"{cls:02d}"
            d.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d%H%M%S")
            for i, crop in enumerate(tr.samples or [tr.best_crop]):
                imwrite(d / f"{stamp}_{i}.png", crop[:, :, ::-1])
            tr.override = cls          # uygulamada hemen doğru adla göster (model hangisi olursa olsun)
            sid = s.get("scan_of", {}).get(key, s.get("scan_id"))
            if sid and key in s.get("iz_names", {}):
                self.store.relabel(sid, s["iz_names"][key], cls, name, CLASS_TO_CATEGORY.get(cls, ""))
                self.refresh_history()
            self.gallery.upsert(key, thumb(tr.best_crop), name,
                                fmt_time(tr.best_t) if s["kind"] != "fotoğraf" else "etiketlendi")
            self.render_counts()
            self.status.config(text=f"'{name}' olarak etiketlendi · kesitler data/etiketli_kesitler/{cls:02d} "
                                    "(yeniden eğitimde kullanılır)")
            win.destroy()
        btns = ttk.Frame(win)
        btns.grid(row=3, column=1, sticky="e", padx=10, pady=10)
        ttk.Button(btns, text="İptal", command=win.destroy).pack(side="right")
        ttk.Button(btns, text="Kaydet", command=ok).pack(side="right", padx=6)
        lb.bind("<Double-1>", ok)
        win.bind("<Return>", ok)

    def render_counts(self):
        s = self.session
        if not s:
            return
        rows, total = self.count_rows(s)
        self.det_tree.delete(*self.det_tree.get_children())
        for r in rows:
            self.det_tree.insert("", "end", values=r)
        self.summary.config(text=(f"{total} levha bulundu" if total else "Levha bulunamadı")
                            + (f" ({len(rows)} farklı tür)." if total else "."))

    @staticmethod
    def shown_det(d, tr):
        """Kutunun etiketi: izin oylanmış sınıfı. Trafik ışığında ise o karedeki renk (ışık değişir)."""
        from pipeline import Detection
        from tracking import CLASS_TO_CATEGORY
        if tr.category == "Trafik ışığı" and CLASS_TO_CATEGORY.get(d.class_id) == "Trafik ışığı":
            return Detection(d.box, d.det_conf, d.class_id, d.cls_conf, d.name)
        return Detection(d.box, d.det_conf, tr.cls, tr.conf, tr.name)

    def unknown_ok(self, tr_or_cls):
        """Tanınmayan levhalar yalnızca kutucuk işaretliyse gösterilir/sayılır/kaydedilir."""
        from classes import UNKNOWN_CLASS
        cls = int(tr_or_cls.cls if hasattr(tr_or_cls, "cls") else tr_or_cls)
        return self.show_unknown or cls != UNKNOWN_CLASS

    def on_unknown_toggle(self):
        self.show_unknown = self.unknown_var.get()
        s = self.session
        if s is not None:            # liste ve galeri hemen güncellensin (duraklatılmış/bitmiş olsa da)
            self.ui_counts(*self.count_rows(s))
            if "sent" in s:
                self.sync_gallery(s, s["sent"])

    @staticmethod
    def count_rows(s):
        agg = {}
        for tr in list(s["tracks"].values()):      # anlık kopya: işçi bu sözlüğe ekleme yapıyor olabilir
            if tr.wrong or not s["visible"](tr):
                continue
            a = agg.setdefault(tr.label, [tr.label, tr.category, 0, tr.first_t, 0.0])
            a[2] += 1
            a[3] = min(a[3], tr.first_t)
            a[4] = max(a[4], tr.conf)
        rows = [(n, c, k, fmt_time(t) if s["kind"] != "fotoğraf" else "-", f"%{g * 100:.0f}")
                for n, c, k, t, g in sorted(agg.values(), key=lambda r: r[3])]
        return rows, sum(r[2] for r in rows)

    # -------------------------------------------------------------- olaylar --
    def on_classifier(self, _):
        key = next(k for k, v in CLASSIFIERS.items() if v == self.clf_var.get())
        if key != self.rec_name:
            self.ready = False
            self.set_busy(True, stoppable=False)
            self.job_q.put(("load", key))

    def open_photos(self):
        if not self.ensure_ready():
            return
        paths = filedialog.askopenfilenames(
            title="Fotoğraf seçin", filetypes=[("Görüntüler", " ".join(f"*{e}" for e in sorted(IMG_EXT))),
                                               ("Tüm dosyalar", "*.*")])
        if paths:
            self.start(("photos", list(paths)))

    def open_folder(self):
        if not self.ensure_ready():
            return
        d = filedialog.askdirectory(title="Taranacak klasörü seçin")
        if d:
            paths = sorted(p for p in Path(d).rglob("*") if p.suffix.lower() in IMG_EXT)
            if not paths:
                messagebox.showinfo(APP_NAME, "Bu klasörde görüntü dosyası bulunamadı.")
                return
            if len(paths) > 20 and not messagebox.askyesno(
                    APP_NAME, f"{len(paths)} görüntü taranacak. Devam edilsin mi?"):
                return
            self.start(("photos", paths))

    def open_video(self):
        if not self.ensure_ready():
            return
        p = filedialog.askopenfilename(
            title="Video seçin", filetypes=[("Videolar", " ".join(f"*{e}" for e in sorted(VID_EXT))),
                                            ("Tüm dosyalar", "*.*")])
        if p:
            self.start(("video", p))

    def open_camera(self):
        if not self.ensure_ready():
            return
        self.start(("camera", 0))

    def start(self, job):
        self.stop_evt.clear()
        self.save_req = False
        self.ctrl.update(paused=False, seek=None, step=STEPS[self.step_var.get()], realtime=self.realtime_var.get())
        self.set_busy(True)
        self.det_tree.delete(*self.det_tree.get_children())
        self.gallery.clear()
        self.session = None
        self.open_out_btn.config(state="disabled")
        self.nb.select(0)
        self.job_q.put(job)

    def stop(self):
        self.save_req = True
        self.stop_evt.set()
        self.status.config(text="Kaydediliyor…")

    def on_close(self):
        self.stop_evt.set()
        self.root.after(150, self.root.destroy)

    # ---------------------------------------------------- arayüz kuyruğu --
    COALESCE = {"frame", "position", "counts"}   # yalnızca en sonuncusu önemli

    def poll(self):
        """İşçiden gelen mesajları işler. Bir mesajda hata olsa bile döngü durmaz (aksi halde
        ekran donar); sık gelen görüntü/konum mesajlarından yalnızca en sonuncusu çizilir."""
        try:
            batch, latest = [], {}
            while True:
                try:
                    msg, *a = self.ui_q.get_nowait()
                except queue.Empty:
                    break
                if msg in self.COALESCE:
                    latest[msg] = a
                else:
                    batch.append((msg, a))
            batch += list(latest.items())
            for msg, a in batch:
                try:
                    getattr(self, f"ui_{msg}")(*a)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
        finally:
            self.root.after(30, self.poll)

    def ui_session(self, s):
        self.session = s

    def ui_frame(self, rgb_small, caption):
        self.show_frame(rgb_small)
        self.cap_lbl.config(text=caption)

    def ui_position(self, k, total, fps):
        if not self.dragging:
            self.timeline.configure(to=max(total - 1, 1))
            self.pos_var.set(k)
        self.time_lbl.config(text=f"{fmt_time(k / fps)} / {fmt_time(total / fps)}" if total else fmt_time(k / fps))

    def ui_step(self, label):
        self.step_var.set(label)
        self.status.config(text=f"Video 50 fps'in üstünde: '{label}' seçildi (gerçek hızda oynatmak için)")

    def ui_player(self, on, seekable=True):
        self.show_player(on, seekable)

    def ui_paused(self, paused):
        self.ctrl["paused"] = paused
        self.play_btn.config(text="Devam et" if paused else "Duraklat")

    def ui_gallery(self, key, rgb, title, sub):
        self.gallery.upsert(key, rgb, title, sub)

    def ui_gallery_remove(self, key):
        self.gallery.remove(key)

    def ui_counts(self, rows=None, total=None):
        if rows is None:
            self.render_counts()
            return
        self.det_tree.delete(*self.det_tree.get_children())
        for r in rows:
            self.det_tree.insert("", "end", values=r)
        self.summary.config(text=(f"{total} levha bulundu" if total else "Levha bulunamadı")
                            + (f" ({len(rows)} farklı tür)." if total else "."))

    def ui_status(self, text):
        self.status.config(text=text)

    def ui_output(self, output):
        self.last_output = output
        self.open_out_btn.config(state="normal" if output else "disabled")

    def ui_done(self):
        self.set_busy(False)
        self.show_player(False)
        self.refresh_history()

    def ui_loaded(self, key, info):
        self.rec_name = key
        self.ready = True
        self.clf_var.set(CLASSIFIERS[key])
        self.set_busy(False)
        self.status.config(text=f"Hazır · {info}")
        self.job_q.put(("syscheck",))

    def ui_error(self, text):
        self.set_busy(False)
        self.show_player(False)
        self.status.config(text="Hata oluştu")
        messagebox.showerror(APP_NAME, text)

    def ui_syscheck(self, lines):
        t = self.sys_text
        t.config(state="normal")
        t.delete("1.0", "end")
        for text, tag in lines:
            t.insert("end", text + "\n", tag)
        t.config(state="disabled")

    # ------------------------------------------------------ yeniden eğitim --
    RETRAIN_MODEL = "resnet18_ret_tr"
    RETRAIN_STEPS = [
        ("'Levha değil' ve 'Tanınmayan' verisi hazırlanıyor", ["src/build_reject_data.py", "--tr"]),
        # --dis: MTSD ve DFG kesitleri (data/mtsd/kesitler, data/dfg/kesitler) varsa onlar da eklenir
        ("Türk levhası verisi hazırlanıyor", ["src/build_turkish_data.py", "--dis"]),
        ("Model eğitiliyor (15 epoch)", ["src/train_classifier.py", "--model", "resnet18", "--tr", "--tr-cache", "tr_dis"]),
        ("Açık küme prototipleri hesaplanıyor", ["src/build_prototypes.py", "resnet18_ret_tr", "tr_dis"]),
    ]

    @staticmethod
    def feedback_counts():
        d = ROOT / "data"
        wrong = len(list((d / "yanlis_tespitler").glob("*.png"))) if (d / "yanlis_tespitler").exists() else 0
        lab = len(list((d / "etiketli_kesitler").rglob("*.png"))) if (d / "etiketli_kesitler").exists() else 0
        return wrong, lab

    def start_retrain(self):
        if self.busy:
            messagebox.showinfo(APP_NAME, "Önce devam eden taramayı bitirin (Bitir ve kaydet).")
            return
        missing = [n for n in ("roboflow_tr", "gtsrb", "gtsdb_1cls", "turkiye_wikimedia") if not (ROOT / "data" / n).exists()]
        if missing:
            messagebox.showerror(APP_NAME, "Yeniden eğitim için eğitim verileri gerekli, bulunamadı:\n"
                                 + ", ".join(f"data/{m}" for m in missing))
            return
        wrong, lab = self.feedback_counts()
        if not messagebox.askyesno(
                APP_NAME, f"Geri bildirimler:\n  • {wrong} yanlış tespit kesiti\n  • {lab} etiketlenmiş levha kesiti\n\n"
                          "Model bu örneklerle birlikte yeniden eğitilecek (yaklaşık 15-20 dakika). "
                          "Mevcut model yedeklenir; eğitim başarısız olursa geri yüklenir.\n\n"
                          "Eğitim sırasında tarama yapılamaz. Başlatılsın mı?"):
            return
        self.set_busy(True, stoppable=False)
        win = tk.Toplevel(self.root)
        win.title("Modeli yeniden eğitme")
        win.geometry(f"{int(760 * self.k)}x{int(420 * self.k)}")
        self.rt_step = ttk.Label(win, text="Başlıyor…", padding=8, font=("Segoe UI", 10, "bold"))
        self.rt_step.pack(anchor="w")
        self.rt_text = tk.Text(win, font=("Consolas", 9), relief="flat", bg=PALETTE["surface"], padx=10, pady=8)
        self.rt_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.rt_win = win
        threading.Thread(target=self.retrain_worker, daemon=True).start()

    def retrain_worker(self):
        import shutil
        import subprocess
        model = ROOT / "models" / f"{self.RETRAIN_MODEL}.pt"
        files = [model, ROOT / "models" / f"{self.RETRAIN_MODEL}_prototip.npz"]   # model ve prototipleri birlikte
        backup = ROOT / "models" / "yedek" / datetime.now().strftime("%Y%m%d_%H%M%S")
        backup.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.exists():
                shutil.copy2(f, backup / f.name)
        py = Path(sys.executable).with_name("python.exe")
        py = py if py.exists() else Path(sys.executable)
        ok = True
        for i, (label, args) in enumerate(self.RETRAIN_STEPS, 1):
            self.post("rt_step", f"Adım {i}/{len(self.RETRAIN_STEPS)}: {label}…")
            proc = subprocess.Popen([str(py), *args], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", creationflags=0x08000000,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            for line in proc.stdout:
                line = line.strip()
                if line and "it/s" not in line and "s/it" not in line:
                    self.post("rt_log", line[:200])
            if proc.wait() != 0:
                ok = False
                break
        if not ok and (backup / model.name).exists():
            for f in files:
                if (backup / f.name).exists():
                    shutil.copy2(backup / f.name, f)
            self.post("rt_log", "Eğitim başarısız oldu; önceki model geri yüklendi.")
        self.post("rt_done", ok, str(backup))

    def ui_rt_step(self, text):
        if getattr(self, "rt_win", None) and self.rt_win.winfo_exists():
            self.rt_step.config(text=text)
            self.rt_text.insert("end", f"\n=== {text}\n")
            self.rt_text.see("end")

    def ui_rt_log(self, line):
        if getattr(self, "rt_win", None) and self.rt_win.winfo_exists():
            self.rt_text.insert("end", line + "\n")
            self.rt_text.see("end")

    def ui_rt_done(self, ok, backup):
        self.set_busy(False)
        if ok:
            self.ui_rt_step("Bitti · yeni model yükleniyor")
            self.ready = False
            self.set_busy(True, stoppable=False)
            self.clf_var.set(CLASSIFIERS[self.RETRAIN_MODEL])
            self.rec_name = None
            self.job_q.put(("load", self.RETRAIN_MODEL))
            messagebox.showinfo(APP_NAME, f"Model yeniden eğitildi ve yüklendi.\nÖnceki model yedeği: {backup}")
        else:
            self.ui_rt_step("Başarısız")
            messagebox.showerror(APP_NAME, "Yeniden eğitim başarısız oldu; önceki model kullanılmaya devam ediyor. "
                                           "Ayrıntılar pencerede.")

    # -------------------------------------------------------------- geçmiş --
    def refresh_history(self):
        self.hist.delete(*self.hist.get_children())
        for sid, tarih, tur, kaynak, n, ozet, *_ in self.store.scans():
            self.hist.insert("", "end", iid=str(sid),
                             values=(sid, tarih, tur, short(Path(kaynak).name if tur != "kamera" else kaynak, 40),
                                     n, ozet))
        n, m = self.store.stats()
        self.hist_stats.config(text=f"{n} tarama · {m} tespit kaydı")

    def selected_ids(self):
        return [int(i) for i in self.hist.selection()]

    def open_selected_output(self):
        ids = self.selected_ids()
        if not ids:
            return
        row = next(r for r in self.store.scans() if r[0] == ids[0])
        if row[6] and Path(row[6]).exists():
            self.open_path(row[6])
        else:
            messagebox.showinfo(APP_NAME, "Bu taramanın çıktı dosyası bulunamadı.")

    def delete_selected(self):
        ids = self.selected_ids()
        if not ids:
            return
        if not messagebox.askyesno(APP_NAME, f"{len(ids)} tarama kaydı silinsin mi?\n"
                                             "(İşaretlenmiş çıktı dosyaları diskte kalır.)"):
            return
        self.store.delete(ids)
        self.refresh_history()

    def export(self):
        paths = self.store.export_csv()
        if messagebox.askyesno(APP_NAME, "Dışa aktarıldı:\n" + "\n".join(p.name for p in paths)
                               + "\n\nKlasör açılsın mı?"):
            self.open_path(paths[0].parent)

    def show_details(self):
        ids = self.selected_ids()
        if not ids:
            return
        sid = ids[0]
        row = next(r for r in self.store.scans() if r[0] == sid)
        _, tarih, tur, kaynak, n, ozet, cikti, kare, sure = row
        win = tk.Toplevel(self.root)
        win.title(f"Tarama {sid} · {Path(kaynak).name}")
        win.geometry(f"{int(980 * self.k)}x{int(620 * self.k)}")
        info = (f"Tarih: {tarih}    Tür: {tur}    Kare: {kare}    Süre: {sure:.1f} sn    Levha: {n}\n"
                f"Kaynak: {kaynak}\nÇıktı: {cikti or '-'}")
        ttk.Label(win, text=info, padding=8, justify="left").pack(anchor="w")
        signs = self.store.signs(sid)
        if signs:
            ttk.Label(win, text="Bulunan levhalar (her satır bir levha)", style="Title.TLabel",
                      padding=(8, 0)).pack(anchor="w")
            fr = ttk.Frame(win)
            fr.pack(fill="both", expand=True, padx=8, pady=(2, 8))
            st = ttk.Style()
            st.configure("Thumbs.Treeview", rowheight=int(56 * self.k))
            t1 = ttk.Treeview(fr, columns=("l", "k", "i", "s", "n", "g", "y"), show="tree headings",
                              style="Thumbs.Treeview")
            t1.column("#0", width=int(70 * self.k), stretch=False)
            for c, h, w in (("l", "Levha", 200), ("k", "Kategori", 110), ("i", "İlk görülme", 90),
                            ("s", "Son görülme", 90), ("n", "Kare", 60), ("g", "Güven", 70), ("y", "Durum", 110)):
                t1.heading(c, text=h)
                t1.column(c, width=int(w * self.k), anchor="w" if c in ("l", "k", "y") else "e")
            win._imgs = []
            for iz, lev, kat, ilk, son, kn, g, _, kesit, yanlis in signs:
                img = ""
                if kesit and Path(kesit).exists():
                    arr = imread(kesit)
                    if arr is not None:
                        ph = ImageTk.PhotoImage(Image.fromarray(thumb(arr[:, :, ::-1], int(50 * self.k))))
                        win._imgs.append(ph)
                        img = ph
                t1.insert("", "end", image=img, values=(lev, kat, fmt_time(ilk), fmt_time(son), kn,
                                                        f"%{g * 100:.0f}", "yanlış tespit" if yanlis else ""))
            sb = ttk.Scrollbar(fr, orient="vertical", command=t1.yview)
            t1.configure(yscrollcommand=sb.set)
            t1.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            ttk.Button(win, text="Levha görüntüleri klasörünü aç",
                       command=lambda: self.open_path(Path(signs[0][8]).parent if signs[0][8] else None)).pack(
                anchor="w", padx=8, pady=(0, 8))
            return
        # Eski kayıtlar (levha tablosu olmayan): kare bazlı özet
        ttk.Label(win, text="Tüm tespitler", style="Title.TLabel", padding=(8, 0)).pack(anchor="w")
        fr = ttk.Frame(win)
        fr.pack(fill="both", expand=True, padx=8, pady=(2, 8))
        cols = ("kare", "zaman", "levha", "kategori", "sg", "tg")
        t2 = ttk.Treeview(fr, columns=cols, show="headings")
        for c, h in zip(cols, ("Kare", "Zaman", "Levha", "Kategori", "Sınıf güveni", "Tespit güveni")):
            t2.heading(c, text=h)
        for k, z, lev, kat, sg, tg, *_ in self.store.detections(sid):
            t2.insert("", "end", values=(k, fmt_time(z), lev, kat, f"%{sg * 100:.1f}", f"%{tg * 100:.1f}"))
        t2.pack(fill="both", expand=True)

    # ============================================================ İŞÇİ ======
    def post(self, *msg):
        self.ui_q.put(msg)

    def worker(self):
        while True:
            job = self.job_q.get()
            try:
                getattr(self, f"job_{job[0]}")(*job[1:])
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.post("error", f"{type(e).__name__}: {e}")

    def job_load(self, key):
        if key is None:
            self.post("error", "models/ klasöründe sınıflandırıcı modeli bulunamadı.\n"
                               "README'deki eğitim adımlarını çalıştırın.")
            self.job_syscheck()
            return
        missing = [m for m in REQUIRED_MODELS if not (ROOT / "models" / m).exists()]
        if missing:
            self.post("error", f"Eksik model dosyası: {', '.join(missing)}")
            self.job_syscheck()
            return
        self.post("status", f"Modeller yükleniyor ({CLASSIFIERS[key]})…")
        t = time.time()
        from pipeline import TrafficSignRecognizer
        self.rec = TrafficSignRecognizer(classifier=key)
        self.rec(np.zeros((640, 640, 3), np.uint8))
        import torch
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        det = "Türk sahneleriyle eğitilmiş" if self.rec.detector_name.endswith("_tr") else "GTSDB"
        self.post("loaded", key, f"{CLASSIFIERS[key]} · tespit: {det} · {dev} · {time.time() - t:.1f} sn'de yüklendi")

    def save_signs(self, s, scan_stamp):
        """Onaylanmış izlerin ekran görüntülerini diske yazar, veritabanı satırlarını hazırlar."""
        folder = self.store.crop_dir / scan_stamp
        folder.mkdir(parents=True, exist_ok=True)
        signs, dets = [], []
        s["iz_names"] = {}
        for i, (key, tr) in enumerate(sorted(s["tracks"].items(), key=lambda kv: kv[1].first_t)):
            if tr.wrong or not s["visible"](tr):
                continue
            name = f"{i + 1:03d}"
            s["iz_names"][key] = name
            p = folder / f"{name}_{tr.name.replace(' ', '_')}.jpg"
            imwrite(p, tr.best_crop[:, :, ::-1])
            signs.append(dict(iz=name, sinif_id=tr.cls, levha=tr.name, kategori=tr.category, ilk_sn=tr.first_t,
                              son_sn=tr.last_t, kare_sayisi=tr.n, guven=tr.conf, en_iyi_kare=tr.best_frame, kesit=p))
            from pipeline import Detection
            for k, t, box, dc in tr.frames:
                dets.append((k, t, Detection(box, dc, tr.cls, tr.conf, tr.name), tr.category))
        return signs, dets

    def sync_gallery(self, s, sent):
        """Galeriyi izlerle eşitler: yeni/iyileşen kesitleri ekler, reddedilenleri çıkarır."""
        for key, tr in list(s["tracks"].items()):     # anlık kopya: iki iş parçacığından çağrılabilir
            vis = s["visible"](tr) and not tr.wrong
            if vis and sent.get(key) != (tr.best_frame, tr.cls):
                sent[key] = (tr.best_frame, tr.cls)
                when = fmt_time(tr.best_t) if s["kind"] != "fotoğraf" else f"%{tr.conf * 100:.0f}"
                self.post("gallery", key, thumb(tr.best_crop), tr.label, when)
            elif not vis and key in sent:
                sent.pop(key)
                self.post("gallery_remove", key)
        for key in [k for k in list(sent) if k not in s["tracks"]]:   # başka bir izle birleştirildi
            sent.pop(key)
            self.post("gallery_remove", key)

    def job_photos(self, paths):
        import cv2
        from classes import REJECT_CLASS
        from tracking import SignTracker, confident
        n = len(paths)
        visible = lambda tr: (tr.n >= 1 and tr.cls != REJECT_CLASS and not tr.wrong  # noqa: E731
                             and (tr.override is not None or confident(tr.cls, tr.conf)) and self.unknown_ok(tr))
        # Tüm fotoğrafların levhaları tek galeride: anahtarlar fotoğraf sırasıyla benzersiz yapılır
        sent = {}
        s = {"kind": "fotoğraf", "source": None, "tracks": {}, "visible": visible, "scan_of": {}, "iz_names": {},
             "sent": sent}
        self.post("session", s)
        for i, p in enumerate(paths):
            if self.stop_evt.is_set():
                break
            self.post("status", f"Taranıyor {i + 1}/{n}: {Path(p).name}")
            img = imread(p)
            if img is None:
                continue
            t = time.perf_counter()
            self.rec.det_conf = self.thr["det"]
            dets = [d for d in self.rec(img) if d.score >= self.thr["min"]]
            dt = time.perf_counter() - t
            trk = SignTracker(min_frames=1)          # fotoğrafta her tespit bir levha
            trk.update(0, 0.0, dets, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            one = {"kind": "fotoğraf", "tracks": {(i,) + k: tr for k, tr in trk.tracks.items()},
                   "visible": visible}
            out = self.rec.draw(img, [d for d in dets if self.unknown_ok(d.class_id)])
            out_path = self.store.output_path(Path(p).name, ".jpg")
            imwrite(out_path, out)
            signs, det_rows = self.save_signs(one, f"{datetime.now():%Y%m%d_%H%M%S}_{i:03d}")
            sid = self.store.add_scan("fotoğraf", p, self.rec_name, 1, dt, det_rows, out_path, signs)
            s["tracks"].update(one["tracks"])
            s["iz_names"].update(one["iz_names"])
            s["scan_of"].update({key: sid for key in one["tracks"]})
            self.post("frame", self.fit(out), f"{Path(p).name}  ·  {img.shape[1]}×{img.shape[0]}  ·  {dt * 1000:.0f} ms")
            rows, n_signs = self.count_rows(s)
            self.post("counts", rows, n_signs)
            self.sync_gallery(s, sent)
            self.post("output", out_path)
        total = sum(1 for tr in s["tracks"].values() if visible(tr))
        self.post("status", f"Bitti · {n} görüntü, {total} levha · sonuçlar Geçmiş sekmesinde")
        self.post("done")

    def job_video(self, path):
        import cv2
        tmp = None
        cap = open_capture(str(path))
        if not cap.isOpened():
            import shutil
            import tempfile
            tmp = Path(tempfile.gettempdir()) / f"yolisareti_video{Path(path).suffix}"
            shutil.copyfile(path, tmp)
            cap = open_capture(str(tmp))
        if not cap.isOpened():
            self.post("error", f"Video açılamadı:\n{path}")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if fps >= 50 and self.ctrl.get("step", 1) == 1:
            # 60 fps videoda her kareyi işlemek gerçek hızın altında kalıyor (~48 kare/sn); takip her
            # 2. karede de aynı sonucu veriyor. Kullanıcı isterse "Her kare"yi yeniden seçebilir.
            self.ctrl["step"] = 2
            self.post("step", "Her 2. kare (2× hızlı)")
        self.post("player", True, True)
        self._stream(cap, "video", path, fps, total)
        if tmp and tmp.exists():
            tmp.unlink()

    def job_camera(self, index):
        import cv2
        self.post("status", "Kamera açılıyor…")
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.post("error", "Kamera açılamadı. Bağlı bir kamera olduğundan ve başka bir "
                               "uygulamanın kullanmadığından emin olun.")
            return
        self.post("player", True, False)
        self._stream(cap, "kamera", f"Kamera {index}", 20.0, 0)

    def _stream(self, cap, kind, source, fps, total):
        """Video ve kamera: takip, oynatıcı denetimi (duraklat/atla), galeri, kayıt."""
        import cv2
        from pipeline import Detection
        from tracking import SignTracker
        self.rec.reset_tracker()
        trk = SignTracker(min_frames=3)
        sent = {}
        s = {"kind": kind, "source": source, "fps": fps, "total": total, "tracks": trk.tracks,
             "visible": lambda tr: trk.visible(tr) and self.unknown_ok(tr), "sent": sent}
        self.post("session", s)
        out_path = self.store.output_path(Path(source).name if kind == "video" else "kamera", ".mp4")
        # İşlenmiş video önce geçici klasöre yazılır; çıktılar klasörüne yalnızca 'Bitir ve kaydet' ile taşınır
        import shutil
        import tempfile
        for old in Path(tempfile.gettempdir()).glob("yolisareti_cikti_*.mp4"):   # önceki yarım kalanlar
            try:
                old.unlink()
            except OSError:
                pass
        tmp_out = Path(tempfile.gettempdir()) / f"yolisareti_cikti_{out_path.name}"
        # İşlenmiş videoyu yazmak ~14 ms/kare sürüyor: ayrı iş parçacığında, görüntüyü bekletmeden
        wq = queue.Queue(maxsize=48)

        def writer_loop():
            writer = None
            while True:
                item = wq.get()
                if item is None:
                    break
                if writer is None:
                    h, w = item.shape[:2]
                    writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(item)
            if writer is not None:
                writer.release()
        wt = threading.Thread(target=writer_loop, daemon=True)
        wt.start()
        # Kare okuma ayrı iş parçacığında: video çözme (AV1/H.264, ~4-13 ms/kare) GPU işlemiyle
        # aynı anda yapılır. Atlamalar "nesil" numarasıyla yönetilir: eski nesilden kalan kareler atılır.
        fq = queue.Queue(maxsize=6)
        rd = {"gen": 0, "seek": None}          # ana döngü yazar, okuyucu okur

        def reader_loop():
            gen, pos = 0, 0
            at_end = False
            while not self.stop_evt.is_set():
                req = rd["seek"]
                if req is not None and req[0] != gen:
                    gen, pos = req
                    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                    at_end = False
                if at_end:
                    time.sleep(0.02)
                    continue
                ok, frame = cap.read()
                item = (gen, pos, frame if ok else None)
                if not ok:
                    at_end = True
                else:
                    step = self.ctrl.get("step", 1) if kind == "video" else 1
                    for _ in range(step - 1):
                        cap.grab()
                    pos += step
                while not self.stop_evt.is_set():        # kuyruk doluysa (duraklatıldı) bekle, atlamaya duyarlı kal
                    try:
                        fq.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        r = rd["seek"]
                        if r is not None and r[0] != gen:
                            break
                if not ok and kind != "video":
                    break

        rt = threading.Thread(target=reader_loop, daemon=True)
        rt.start()
        gen = 0
        processed = 0
        t0 = time.perf_counter()
        rate = []                 # son işlenen karelerin zamanları (anlık hız)
        last_ui = 0.0
        ended = False
        clock = None              # gerçek hızda oynatma için (duvar saati, kare) başlangıcı
        self.post("status", ("Video işleniyor" if kind == "video" else "Kamera çalışıyor")
                  + " · boşluk: duraklat/devam, ←/→: 5 sn · kaydetmek için 'Bitir ve kaydet'")
        single = False
        while not self.stop_evt.is_set():
            seek = self.ctrl.get("seek")
            if seek is not None and kind == "video":
                self.ctrl["seek"] = None
                gen += 1
                rd["seek"] = (gen, int(seek))
                self.rec.reset_tracker()
                trk.new_segment()
                ended = False
                clock = None
                single = self.ctrl["paused"]     # duraklatılmışsa yalnızca o kareyi göster
            elif (self.ctrl["paused"] and not single) or ended:
                clock = None
                time.sleep(0.03)
                continue
            try:
                g, k, frame = fq.get(timeout=0.1)
            except queue.Empty:
                continue
            if g != gen:
                continue                         # atlamadan önce okunmuş kare
            if frame is None:
                if kind == "video":
                    ended = True
                    self.post("paused", True)
                    self.post("status", "Video sona erdi · geri sarabilir veya 'Bitir ve kaydet'e basabilirsiniz")
                    continue
                break
            t = k / fps
            self.rec.det_conf = self.thr["det"]
            # Ekranda gösterilmiş bir ize ait tespitler eşikten geçirilmez: uzaktaki ışığın güveni
            # eşiğin çevresinde gidip geldiğinde kutu yanıp sönmesin
            dets = [d for d in self.rec(frame, track=True)
                    if d.det_conf * d.cls_conf >= self.thr["min"] * 0.5 or trk.was_shown(d)]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            shown = trk.update(k, t, dets, rgb)
            disp = []
            for d, tr in shown:
                if tr.wrong or not self.unknown_ok(tr):
                    continue
                if tr.shown_det is None and d.det_conf * tr.conf < self.thr["min"]:
                    continue                     # gösterim eşiği yalnızca ilk gösterimde
                tr.shown_det, tr.shown_k = self.shown_det(d, tr), k
                disp.append(tr.shown_det)
            # Gösterilmiş ama bu karede tespit edilemeyen izler, görüntüleri o noktada durdukça tutulur
            disp += [hd for hd, tr in trk.held(k, t, dets) if self.unknown_ok(tr)]
            if single:
                # Duraklatılmışken atlandı: izler henüz onaylanmadı, o karedeki tüm geçerli tespitleri göster
                from classes import REJECT_CLASS
                disp = [d for d in dets if d.class_id != REJECT_CLASS and self.unknown_ok(d.class_id)
                        and d.score >= self.thr["min"]]
            out = self.rec.draw(frame, disp)
            wq.put(out)
            processed += 1
            now = time.perf_counter()
            rate.append(now)
            while rate and now - rate[0] > 2.0:
                rate.pop(0)
            if single or now - last_ui > 0.06:
                last_ui = now
                speed = (len(rate) - 1) / max(rate[-1] - rate[0], 1e-6) if len(rate) > 1 else 0.0
                name = Path(source).name if kind == "video" else source
                self.post("frame", self.fit(out), f"{name}  ·  {fmt_time(t)}  ·  {speed:.0f} kare/sn işleniyor")
                self.post("position", k, total, fps)
                rows, n_signs = self.count_rows(s)        # sayım işçide: sözlük burada değişiyor
                self.post("counts", rows, n_signs)
                self.sync_gallery(s, sent)
            was_single, single = single, False
            # Gerçek hız: işleme videodan hızlıysa videonun kendi hızında bekle
            if kind == "video" and self.ctrl.get("realtime", True) and not was_single:
                if clock is None:
                    clock = (time.perf_counter(), k)
                else:
                    ahead = (k - clock[1]) / fps - (time.perf_counter() - clock[0])
                    if ahead > 0:
                        time.sleep(min(ahead, 0.5))
                    elif ahead < -1.0:          # çok geride kaldıysa saati yeniden kur
                        clock = (time.perf_counter(), k)
        rt.join(timeout=2)
        cap.release()
        wq.put(None)
        wt.join()
        if processed == 0 or not self.save_req:
            # 'Bitir ve kaydet'e basılmadı (pencere kapatıldı): video ve kayıtlar saklanmaz
            tmp_out.unlink(missing_ok=True)
            if processed == 0:
                self.post("error", "Kaynaktan hiç kare okunamadı.")
            return
        shutil.move(str(tmp_out), str(out_path))
        dt = time.perf_counter() - t0
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
        signs, det_rows = self.save_signs(s, stamp)
        s["scan_id"] = self.store.add_scan(kind, source, self.rec_name, processed, dt, det_rows, out_path, signs)
        rows, n_signs = self.count_rows(s)
        self.post("counts", rows, n_signs)
        self.sync_gallery(s, sent)
        self.post("output", out_path)
        self.post("status", f"Kaydedildi · {len(signs)} levha, {processed} kare işlendi · sonuçlar Geçmiş sekmesinde")
        self.post("done")

    def job_syscheck(self):
        lines = [("PYTHON", "h"), (f"  Sürüm      : {platform.python_version()}", None),
                 (f"  Yorumlayıcı: {sys.executable}", None), ("", None), ("PAKETLER", "h")]
        for mod, label in (("torch", "PyTorch"), ("torchvision", "torchvision"), ("ultralytics", "Ultralytics"),
                           ("lap", "lap (takip)"), ("cv2", "OpenCV"), ("numpy", "NumPy"), ("PIL", "Pillow"),
                           ("sklearn", "scikit-learn")):
            try:
                v = getattr(importlib.import_module(mod), "__version__", "?")
                lines.append((f"  ✔ {label:12s} {v}", "ok"))
            except Exception as e:  # noqa: BLE001
                lines.append((f"  ✘ {label:12s} yüklü değil ({type(e).__name__})", "bad"))
        lines += [("", None), ("DONANIM", "h")]
        try:
            import torch
            if torch.cuda.is_available():
                p = torch.cuda.get_device_properties(0)
                lines.append((f"  ✔ GPU: {p.name} ({p.total_memory / 2**30:.0f} GB), CUDA {torch.version.cuda}", "ok"))
            else:
                lines.append(("  ! GPU bulunamadı: CPU kullanılıyor (video taraması yavaş olur)", "bad"))
        except Exception:  # noqa: BLE001
            lines.append(("  ✘ PyTorch yüklenemedi", "bad"))
        lines += [("", None), ("MODEL DOSYALARI", "h")]
        for m in ["yolo_1cls.pt", "yolo_1cls_tr.pt", "yolo_1cls_tr_ttlr2.pt"] + [f"{k}.pt" for k in CLASSIFIERS]:
            p = ROOT / "models" / m
            if p.exists():
                lines.append((f"  ✔ {m:22s} {p.stat().st_size / 1e6:6.1f} MB", "ok"))
            else:
                lines.append((f"  {'✘' if m in REQUIRED_MODELS else '·'} {m:22s} yok",
                              "bad" if m in REQUIRED_MODELS else None))
        nfb, nlab = self.feedback_counts()
        n, m = self.store.stats()
        lines += [("", None), ("KAYITLAR", "h"), (f"  Veritabanı : {self.store.db_path}", None),
                  (f"  Çıktılar   : {self.store.out_dir}", None),
                  (f"  Görüntüler : {self.store.crop_dir}", None), (f"  {n} tarama, {m} tespit kaydı", None),
                  (f"  Geri bildirim: {nfb} yanlış tespit, {nlab} etiketlenmiş levha kesiti "
                   "(\"Geri bildirimlerle modeli yeniden eğit\" ile modele öğretilir)", None),
                  ("", None), ("PROJE", "h"), (f"  {ROOT}", None)]
        if self.rec is not None:
            lines.append((f"  Etkin sınıflandırıcı: {CLASSIFIERS.get(self.rec_name, self.rec_name)}", "ok"))
        self.post("syscheck", lines)


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
