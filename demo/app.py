"""Yol İşareti Tanıma - Streamlit demo arayüzü.

Çalıştırma:  streamlit run demo/app.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from pipeline import TrafficSignRecognizer  # noqa: E402

st.set_page_config(page_title="Yol İşareti Tanıma", layout="wide")
st.title("Yol İşareti Tanıma")
st.caption("YOLOv8 levhanın yerini bulur, CNN veya ResNet18 hangi levha olduğunu söyler.")

available = [p.stem for p in (ROOT / "models").glob("*.pt")
             if p.stem.startswith(("cnn", "resnet18"))]
if not (ROOT / "models" / "yolo_1cls.pt").exists() or not available:
    st.error("Eğitilmiş model bulunamadı. Önce README'deki eğitim adımlarını çalıştırın.")
    st.stop()

with st.sidebar:
    st.header("Ayarlar")
    default = available.index("resnet18") if "resnet18" in available else 0
    clf = st.selectbox("Sınıflandırıcı", sorted(available), index=default)
    det_conf = st.slider("Tespit eşiği", 0.05, 0.9, 0.25, 0.05)
    min_score = st.slider("Gösterilecek en düşük toplam güven", 0.0, 0.9, 0.3, 0.05)


@st.cache_resource
def load(clf_name):
    return TrafficSignRecognizer(classifier=clf_name)


rec = load(clf)
rec.det_conf = det_conf

tab_img, tab_vid, tab_ex = st.tabs(["Görüntü", "Video", "Test örnekleri"])


def show_image(img_bgr):
    dets = [d for d in rec(img_bgr) if d.score >= min_score]
    out = rec.draw(img_bgr, dets)
    c1, c2 = st.columns([3, 2])
    c1.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
    with c2:
        st.metric("Bulunan levha", len(dets))
        st.write(f"Tespit {rec.timing['tespit_ms']:.0f} ms, "
                 f"sınıflandırma {rec.timing['siniflandirma_ms']:.0f} ms")
        if dets:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            for d in dets:
                x1, y1, x2, y2 = d.box
                cc1, cc2 = st.columns([1, 4])
                cc1.image(cv2.resize(rgb[y1:y2, x1:x2], (64, 64)))
                cc2.write(f"**{d.name}**  \nSınıf güveni %{d.cls_conf * 100:.1f} · "
                          f"tespit güveni %{d.det_conf * 100:.1f}")


with tab_img:
    files = st.file_uploader("Bir veya birkaç görüntü yükleyin", type=["jpg", "jpeg", "png", "ppm", "bmp"],
                             accept_multiple_files=True)
    for f in files or []:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        st.subheader(f.name)
        show_image(img)

with tab_vid:
    vf = st.file_uploader("Video yükleyin", type=["mp4", "avi", "mov", "mkv"])
    if vf is not None:
        tmp_in = Path(tempfile.gettempdir()) / f"in_{vf.name}"
        tmp_in.write_bytes(vf.read())
        cap = cv2.VideoCapture(str(tmp_in))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tmp_out = Path(tempfile.gettempdir()) / "sonuc.webm"
        writer = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
        bar = st.progress(0.0, text="Video işleniyor")
        counts = {}
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            dets = [d for d in rec(frame) if d.score >= min_score]
            for d in dets:
                counts[d.name] = counts.get(d.name, 0) + 1
            writer.write(rec.draw(frame, dets))
            i += 1
            bar.progress(min(i / max(n, 1), 1.0), text=f"Kare {i}/{n}")
        cap.release()
        writer.release()
        st.video(str(tmp_out))
        if counts:
            st.write("Levhaların göründüğü kare sayısı")
            st.dataframe(pd.DataFrame(sorted(counts.items(), key=lambda t: -t[1]),
                                      columns=["Levha", "Kare"]), hide_index=True)

with tab_ex:
    test_dir = ROOT / "data" / "gtsdb_1cls" / "images" / "test"
    if test_dir.exists():
        imgs = sorted(test_dir.glob("*.jpg"))
        label_dir = test_dir.parent.parent / "labels" / "test"
        only_signs = st.checkbox("Yalnızca levha içeren görüntüler", value=True)
        if only_signs:
            imgs = [p for p in imgs if (label_dir / f"{p.stem}.txt").read_text().strip()]
        if "ex_idx" not in st.session_state or st.session_state.ex_idx >= len(imgs):
            st.session_state.ex_idx = 0
        c1, c2, c3 = st.columns(3)
        if c1.button("◀ Önceki"):
            st.session_state.ex_idx = (st.session_state.ex_idx - 1) % len(imgs)
        if c2.button("Sonraki ▶"):
            st.session_state.ex_idx = (st.session_state.ex_idx + 1) % len(imgs)
        if c3.button("Rastgele"):
            st.session_state.ex_idx = int(np.random.randint(len(imgs)))
        p = imgs[st.session_state.ex_idx]
        n_true = len((label_dir / f"{p.stem}.txt").read_text().strip().splitlines())
        st.subheader(f"{p.name}  ({st.session_state.ex_idx + 1}/{len(imgs)}, gerçekte {n_true} levha)")
        show_image(cv2.imread(str(p)))
    else:
        st.info("GTSDB test görüntüleri bulunamadı.")
