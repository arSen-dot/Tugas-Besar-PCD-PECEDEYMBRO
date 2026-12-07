"""Pipeline PECEDEYMBRO — penggantian latar foto formal otomatis.

Fungsi-fungsi di sini diekstrak verbatim dari
`notebooks/notebook-ganti-latar-foto-formal-modnet.ipynb`
(sel pra-pemrosesan, MODNet, baseline, pembersihan alpha,
perbaikan lubang, dan compositing), lalu dirapikan supaya bisa
dipakai ulang oleh `app.py` dan `evaluate.py`.

Perbedaan dari notebook:
- Tidak ada load model di level modul — model di-load sekali lewat
  `load_modnet()` saat aplikasi/evaluasi start.
- `torch` di-import di dalam fungsi MODNet saja, supaya fungsi
  klasik (Otsu / GrabCut / compositing) tetap bisa dipakai
  tanpa PyTorch.
- Path model/repo dilewatkan sebagai argumen, bukan global `WORK`.
"""
import os

import cv2
import numpy as np
from PIL import Image


def get_device():
    """'cuda' bila tersedia, kalau tidak 'cpu'."""
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

# --- Pra-pemrosesan & utilitas ---
SIZE_EVAL = 512  # ukuran kerja evaluasi, sesuai proposal
PAKAI_DENOISE = True  # False = Ablasi 2

def denoise_ringan(img):
    # denoising ringan: Gaussian blur 3x3 (proposal: filter Gaussian/median ringan)
    return cv2.GaussianBlur(img, (3, 3), 0)

def resize_kerja(img, alpha_gt=None, size=SIZE_EVAL):
    # normalisasi ukuran kerja 512x512 (INTER_AREA untuk citra; INTER_AREA untuk alpha)
    img_s = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    if alpha_gt is None:
        return img_s
    agt_s = cv2.resize(alpha_gt, (size, size), interpolation=cv2.INTER_AREA)
    return img_s, np.clip(agt_s, 0, 1).astype(np.float32)

def trimap_dari_alpha(alpha_gt, dilate_ksize=15):
    # trimap 0=background, 128=unknown, 255=foreground (konvensi benchmark matting)
    unknown = ((alpha_gt > 0.01) & (alpha_gt < 0.99)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
    unknown = cv2.dilate(unknown, kernel).astype(bool)
    trimap = np.where(alpha_gt >= 0.99, 255, np.where(unknown, 128, 0)).astype(np.uint8)
    return trimap


# --- MODNet: load model (API resmi) & prediksi alpha ---
# torch di-import di dalam fungsi (lazy) — lihat load_modnet / predict_alpha_modnet.

def load_modnet(ckpt_path, modnet_dir, device=None):
    """Load checkpoint MODNet. `modnet_dir` = folder repo MODNet (berisi src/models/modnet.py)."""
    import sys
    import torch
    import torch.nn as nn
    if device is None:
        device = get_device()
    sys.path.insert(0, str(modnet_dir))
    from src.models.modnet import MODNet  # noqa: E402
    modnet = MODNet(backbone_pretrained=False)
    modnet = nn.DataParallel(modnet)
    if device == "cuda":
        modnet = modnet.cuda()
        weights = torch.load(ckpt_path)
    else:
        weights = torch.load(ckpt_path, map_location=torch.device("cpu"))
    modnet.load_state_dict(weights)
    modnet.eval()
    return modnet

REF_SIZE = 512

def predict_alpha_modnet(modnet, img_rgb, device=None):
    # img_rgb: uint8 RGB (ukuran apa pun). Kembalikan alpha float 0..1 seukuran citra asli.
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms
    if device is None:
        device = get_device()
    im_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    im = Image.fromarray(img_rgb)
    im = im_transform(im)[None, :, :, :]
    im_b, im_c, im_h, im_w = im.shape
    # aturan resize resmi MODNet: sisi terpendek -> 512, ukuran kelipatan 32
    if max(im_h, im_w) < REF_SIZE or min(im_h, im_w) > REF_SIZE:
        if im_w >= im_h:
            im_rh = REF_SIZE; im_rw = int(im_w / im_h * REF_SIZE)
        else:
            im_rw = REF_SIZE; im_rh = int(im_h / im_w * REF_SIZE)
    else:
        im_rh, im_rw = im_h, im_w
    im_rw -= im_rw % 32; im_rh -= im_rh % 32
    im = F.interpolate(im, size=(im_rh, im_rw), mode="area")
    with torch.no_grad():
        _, _, matte = modnet(im.cuda() if device == "cuda" else im, True)
    matte = F.interpolate(matte, size=(im_h, im_w), mode="area")
    alpha = matte[0][0].data.cpu().numpy().astype(np.float32)
    return np.clip(alpha, 0, 1)


# --- Baseline: Otsu-morfologi dan GrabCut ---
def otsu_alpha(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (mask > 0).astype(np.uint8)
    # heuristik polaritas: subjek umumnya di tengah citra
    h, w = mask.shape
    tengah = mask[h//4:3*h//4, w//4:3*w//4]
    if tengah.mean() < 0.5:
        mask = 1 - mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask.astype(np.float32)

def grabcut_alpha(img_rgb, mask_otsu, iter_count=5):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    gc_mask = np.where(mask_otsu > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)
    alpha = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.float32)
    return alpha


# --- Pembersihan morfologi alpha ---
PAKAI_MORFOLOGI = True  # False = Ablasi 1
MORPH_KSIZE = 3
FEATHER_SIGMA = 1.5

def bersihkan_alpha(alpha, ksize=MORPH_KSIZE, feather_sigma=FEATHER_SIGMA, pakai_morfologi=PAKAI_MORFOLOGI):
    # alpha: float 0..1. Kembalikan alpha float 0..1 yang sudah dibersihkan.
    a = alpha.astype(np.float32)
    if pakai_morfologi:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        biner = (a >= 0.5).astype(np.uint8)
        biner = cv2.morphologyEx(biner, cv2.MORPH_CLOSE, kernel)
        biner = cv2.morphologyEx(biner, cv2.MORPH_OPEN, kernel)
        a = np.where(biner > 0, a, 0).astype(np.float32)
        a = np.clip(a, 0, 1)
    if feather_sigma and feather_sigma > 0:
        a = cv2.GaussianBlur(a, (0, 0), feather_sigma)
    return np.clip(a, 0, 1)


# --- Perbaikan lubang alpha: GrabCut yang di-seed dari alpha MODNet ---
PERBAIKI_LUBANG = True
GRABCUT_ITER = 5
GRABCUT_MAX_SISI = 512  # GrabCut dijalankan maksimal di ukuran ini (demi kecepatan)
LUBANG_EROSI_PX = 7     # seberapa dalam interior GrabCut dipakai (skala 512)

def grabcut_dari_modnet(img_rgb, alpha, iters=GRABCUT_ITER):
    # img_rgb: uint8 RGB; alpha: float 0..1. Kembalikan mask float 0..1.
    h, w = alpha.shape
    skala = min(1.0, GRABCUT_MAX_SISI / max(h, w))
    if skala < 1.0:
        img_k = cv2.resize(img_rgb, (int(w * skala), int(h * skala)), interpolation=cv2.INTER_AREA)
        a_k = cv2.resize(alpha, (int(w * skala), int(h * skala)), interpolation=cv2.INTER_AREA)
    else:
        img_k, a_k = img_rgb, alpha
    from scipy.ndimage import binary_fill_holes
    fg = (a_k >= 0.5).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    sure_fg = cv2.erode(fg, k5).astype(bool)
    # sure-background = di luar siluet yang DILASI — tapi lubang yang terkurung
    # di dalam badan harus tetap bisa diputuskan GrabCut, jadi isi dulu lubang
    # pada mask (fill_holes tidak menyentuh celah antar kaki yang terbuka)
    fg_isi = binary_fill_holes(fg).astype(np.uint8)
    sure_bg = ~cv2.dilate(fg_isi, k25).astype(bool)
    if sure_fg.sum() == 0 or sure_bg.sum() == 0:
        return (a_k >= 0.5).astype(np.float32)
    mask = np.full(a_k.shape, cv2.GC_PR_FGD, dtype=np.uint8)
    mask[sure_fg] = cv2.GC_FGD
    mask[sure_bg] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_k, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    gc = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    if skala < 1.0:
        gc = cv2.resize(gc, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(gc, 0, 1).astype(np.float32)

def isi_lubang_alpha(alpha, img_rgb, erosi_px=LUBANG_EROSI_PX):
    # Hanya interior hasil GrabCut yang dijadikan lantai alpha.
    gc = grabcut_dari_modnet(img_rgb, alpha)
    erosi = max(1, int(round(erosi_px * max(alpha.shape) / 512)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erosi + 1, 2 * erosi + 1))
    interior = cv2.erode((gc > 0.5).astype(np.uint8), kernel).astype(bool)
    return np.maximum(alpha, interior.astype(np.float32))


# --- Compositing ke latar formal ---
WARNA_LATAR = {"merah": (210, 30, 30), "biru": (30, 80, 200)}

def buat_latar(shape, jenis="merah"):
    h, w = shape[:2]
    return np.full((h, w, 3), WARNA_LATAR[jenis], dtype=np.uint8)

def komposit(img_rgb, alpha, jenis_latar="merah"):
    # alpha float 0..1 seukuran citra. Kembalikan komposit uint8.
    latar = buat_latar(img_rgb.shape, jenis_latar)
    a = np.clip(alpha, 0, 1)[..., None].astype(np.float32)
    hasil = img_rgb.astype(np.float32) * a + latar.astype(np.float32) * (1 - a)
    return np.clip(hasil, 0, 255).astype(np.uint8)

def komposit_gt(img_rgb, alpha_gt, jenis_latar="merah"):
    # komposit ground truth: subjek memakai alpha GT ke latar yang sama
    return komposit(img_rgb, alpha_gt, jenis_latar)


# --- Pipeline lengkap satu foto (dipakai app.py) ---

def proses_foto(img_rgb, modnet=None, metode="MODNet", jenis_latar="merah",
                pakai_denoise=True, pakai_morfologi=True, perbaiki_lubang=True,
                device=None):
    """Jalankan satu foto sampai komposit.

    metode: "MODNet" | "GrabCut" | "Otsu".
    Kembalikan dict {"alpha": ..., "hasil": ..., "waktu_dtk": ...}.
    Untuk metode MODNet, `modnet` harus sudah di-load via load_modnet().
    """
    import time
    t0 = time.perf_counter()
    img_in = denoise_ringan(img_rgb) if pakai_denoise else img_rgb
    if metode == "MODNet":
        if modnet is None:
            raise ValueError("metode MODNet butuh model — load dulu via load_modnet()")
        alpha = predict_alpha_modnet(modnet, img_in, device=device)
        if pakai_morfologi:
            alpha = bersihkan_alpha(alpha)
        if perbaiki_lubang:
            alpha = isi_lubang_alpha(alpha, img_in)
    elif metode == "GrabCut":
        m_otsu = otsu_alpha(img_in)
        alpha = bersihkan_alpha(grabcut_alpha(img_in, m_otsu)) if pakai_morfologi else grabcut_alpha(img_in, m_otsu)
    elif metode == "Otsu":
        alpha = bersihkan_alpha(otsu_alpha(img_in)) if pakai_morfologi else otsu_alpha(img_in)
    else:
        raise ValueError(f"metode tidak dikenal: {metode}")
    hasil = komposit(img_rgb, alpha, jenis_latar)
    return {"alpha": alpha, "hasil": hasil, "waktu_dtk": time.perf_counter() - t0}
