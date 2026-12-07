"""Demo web PECEDEYMBRO — ganti latar foto formal (Streamlit).

Jalankan:
    python -m streamlit run app.py
Lalu buka http://localhost:8501 di browser.
"""
import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from src.download_model import ensure_modnet
from src.pipeline import get_device, load_modnet, proses_foto

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="PECEDEYMBRO — Ganti Latar Foto Formal", layout="wide")
st.title("Ganti Latar Foto Formal Otomatis")
st.caption(
    "Tugas Besar Pengolahan Citra Digital (IF25-40410) — Kelompok PECEDEYMBRO, Kelas RB. "
    "Metode usulan: MODNet trimap-free. Baseline: Otsu–morfologi dan GrabCut."
)

with st.sidebar:
    st.header("Pengaturan")
    metode = st.selectbox("Metode", ["MODNet", "GrabCut", "Otsu"])
    jenis_latar = st.selectbox("Warna latar", ["merah", "biru"])
    pakai_denoise = st.checkbox("Denoise ringan (Gaussian 3×3)", value=True)
    pakai_morfologi = st.checkbox("Pembersihan morfologi alpha", value=True)
    perbaiki_lubang = st.checkbox(
        "Perbaiki lubang alpha (GrabCut dari MODNet)", value=True,
        help="Hanya berpengaruh untuk metode MODNet.",
    )
    st.info(
        "Foto yang di-upload hanya diproses di sesi ini dan tidak disimpan "
        "ke server/repo."
    )


@st.cache_resource(show_spinner="Memuat model MODNet (unduh sekali saat pertama jalan) ...")
def _load_model():
    modnet_dir, ckpt = ensure_modnet()
    return load_modnet(str(ckpt), str(modnet_dir), device=get_device())


uploaded = st.file_uploader("Upload foto portrait (JPG/PNG)", type=["jpg", "jpeg", "png"])

sample_files = sorted((ROOT / "data" / "samples").glob("*.jpg")) + sorted(
    (ROOT / "data" / "samples").glob("*.png")
)
if sample_files and st.button("Pakai foto contoh pertama"):
    uploaded = sample_files[0].open("rb")

if uploaded is not None:
    img_rgb = np.array(Image.open(uploaded).convert("RGB"))
    st.write(f"Ukuran foto: {img_rgb.shape[1]}×{img_rgb.shape[0]} px")

    modnet = None
    if metode == "MODNet":
        modnet = _load_model()

    with st.spinner("Memproses ..."):
        out = proses_foto(
            img_rgb,
            modnet=modnet,
            metode=metode,
            jenis_latar=jenis_latar,
            pakai_denoise=pakai_denoise,
            pakai_morfologi=pakai_morfologi,
            perbaiki_lubang=perbaiki_lubang,
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Asli")
        st.image(img_rgb)
    with col2:
        st.subheader("Alpha MODNet" if metode == "MODNet" else "Alpha")
        st.image((out["alpha"] * 255).astype(np.uint8), clamp=True)
    with col3:
        st.subheader(f"Hasil — latar {jenis_latar}")
        st.image(out["hasil"])

    st.success(f"Selesai dalam {out['waktu_dtk']:.2f} detik.")
    buf = io.BytesIO()
    Image.fromarray(out["hasil"]).save(buf, format="JPEG", quality=92)
    st.download_button(
        "Download hasil (JPG)",
        data=buf.getvalue(),
        file_name=f"hasil_latar_{jenis_latar}.jpg",
        mime="image/jpeg",
    )
else:
    st.info("Upload foto dulu, atau taruh foto demo di `data/samples/` lalu pakai tombol contoh.")
