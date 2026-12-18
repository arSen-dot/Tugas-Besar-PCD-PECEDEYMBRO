"""API web PECEDEYMBRO — ganti latar foto formal (FastAPI).

Lapisan:
- Endpoint/validasi/orkestrasi  : file ini.
- Pengolahan citra              : `src/pipeline.py` (dipakai apa adanya).
- Tampilan/upload/download      : `frontend/` (disajikan lewat StaticFiles).

Jalankan dari root repo:
    uvicorn backend.main:app --reload --port 8000
"""
from __future__ import annotations

import base64
import importlib.util
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

# ---------------------------------------------------------------------------
# Path & konstanta
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
SAMPLES_DIR = ROOT / "data" / "samples"
MODELS_DIR = ROOT / "models"

MAX_UKURAN_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIKSEL = 40_000_000  # guard dekompresi (~40 MP)
ALPHA_PREVIEW_SISI = 256  # alpha dikirim sebagai thumbnail agar header tetap kecil
JPEG_QUALITY = 92

METODE_VALID = {"modnet": "MODNet", "grabcut": "GrabCut", "otsu": "Otsu"}
WARNA_VALID = ("merah", "biru")
CORS_BAWAAN = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8000",
]

logger = logging.getLogger("pecedeymbro.web")
logger.setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.propagate = False


# ---------------------------------------------------------------------------
# Muat modul pipeline tanpa bertabrakan dengan paket `src` milik repo MODNet.
# `src/pipeline.py` melakukan `from src.models.modnet import MODNet` setelah
# menaruh folder MODNet di sys.path. Kalau `src` milik aplikasi sudah masuk
# sys.modules, import itu gagal. Memuat pipeline lewat path dengan nama unik
# membuat `src` tetap bebas untuk repo MODNet, tanpa mengubah isi pipeline.
# ---------------------------------------------------------------------------
def _muat_modul(nama: str, path: Path):
    spec = importlib.util.spec_from_file_location(nama, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak bisa memuat modul {path}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


pipeline = _muat_modul("pecedeymbro_pipeline", ROOT / "src" / "pipeline.py")
download_model = _muat_modul("pecedeymbro_download_model", ROOT / "src" / "download_model.py")


# ---------------------------------------------------------------------------
# Util
# ---------------------------------------------------------------------------
def _origins() -> List[str]:
    """Origin CORS. Default hanya frontend lokal; bisa ditimpa via env."""
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if raw:
        return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    return CORS_BAWAAN


def _alpha_preview_b64(alpha: np.ndarray) -> str:
    """Thumbnail alpha grayscale sebagai data base64 (untuk preview frontend)."""
    a = np.clip(alpha, 0.0, 1.0)
    u8 = (a * 255.0).round().astype(np.uint8)
    im = Image.fromarray(u8)
    im.thumbnail((ALPHA_PREVIEW_SISI, ALPHA_PREVIEW_SISI), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=60, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _baca_gambar(raw: bytes) -> Image.Image:
    """Decode bytes upload menjadi RGB, dengan validasi yang ramah pengguna."""
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > MAX_PIKSEL:
                raise HTTPException(
                    status_code=400,
                    detail="Resolusi foto terlalu besar (maksimum 40 megapiksel).",
                )
            im = ImageOps.exif_transpose(im)
            im.load()
            # PNG transparan: ratakan ke putih supaya tidak jadi hitam.
            if im.mode in ("RGBA", "LA") or (
                im.mode == "P" and "transparency" in im.info
            ):
                rgba = im.convert("RGBA")
                latar = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(latar, rgba)
            return im.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=400,
            detail="File tidak bisa dibaca sebagai gambar JPG/PNG yang valid.",
        ) from exc


def _pesan_model_gagal(exc: BaseException) -> str:
    pesan = str(exc).strip().replace("\n", " ")
    if len(pesan) > 240:
        pesan = pesan[:237] + "..."
    return f"{type(exc).__name__}: {pesan}" if pesan else type(exc).__name__


# ---------------------------------------------------------------------------
# Lifespan: unduh + load model SEKALI saat server start
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.modnet = None
    try:
        app.state.device = pipeline.get_device()
    except Exception as exc:  # mis. torch rusak/DLL tidak lengkap
        app.state.device = "cpu"
        app.state.model_error = _pesan_model_gagal(exc)
        logger.warning("Gagal mendeteksi device, fallback ke CPU: %s", exc)
    else:
        app.state.model_error = None
    app.state.model_lock = threading.Lock()

    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning("Folder models/ tidak bisa dibuat: %s", exc)

    logger.info("Menyiapkan MODNet (device=%s) ...", app.state.device)
    try:
        modnet_dir, ckpt = download_model.ensure_modnet()
    except Exception as exc:  # server tetap hidup; endpoint MODNet -> 503
        app.state.model_error = _pesan_model_gagal(exc)
        logger.exception("Gagal menyiapkan repo/checkpoint MODNet")
    else:
        try:
            app.state.modnet = pipeline.load_modnet(
                str(ckpt), str(modnet_dir), device=app.state.device
            )
            app.state.model_error = None
            logger.info("MODNet siap: %s", ckpt.name)
        except Exception as exc:
            app.state.model_error = _pesan_model_gagal(exc)
            logger.exception("Gagal memuat checkpoint MODNet")

    if app.state.modnet is None:
        logger.warning(
            "MODNet TIDAK aktif; endpoint MODNet akan mengembalikan 503. "
            "Metode Otsu/GrabCut tetap tersedia. Alasan: %s",
            app.state.model_error,
        )

    yield

    app.state.modnet = None
    logger.info("Server berhenti; model dilepas.")


app = FastAPI(
    title="PECEDEYMBRO — Ganti Latar Foto Formal",
    description=(
        "API penggantian latar foto formal dengan MODNet (usulan), "
        "GrabCut, dan Otsu. Tugas Besar Pengolahan Citra Digital ITERA."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
    expose_headers=["X-Process-Time", "X-Metode", "X-Alpha-Preview", "Content-Disposition"],
)


# ---------------------------------------------------------------------------
# Handler error: pesan manusiawi, tanpa stack trace di response
# ---------------------------------------------------------------------------
@app.exception_handler(RequestValidationError)
async def validasi_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={
            "detail": (
                "Permintaan tidak valid. Pastikan field `file` (JPG/PNG) terisi "
                "dan parameter form menggunakan tipe yang benar."
            )
        },
    )


@app.exception_handler(Exception)
async def error_tak_terduga_handler(request: Request, exc: Exception):
    logger.exception("Error tak terduga di %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": (
                "Terjadi kesalahan internal saat memproses permintaan. "
                "Silakan coba lagi."
            )
        },
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/health")
async def health(request: Request) -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": request.app.state.modnet is not None,
        "device": request.app.state.device,
        "model_error": request.app.state.model_error,
    }


@app.get("/api/metode")
async def daftar_metode() -> Dict[str, List[str]]:
    return {"metode": ["MODNet", "GrabCut", "Otsu"], "warna": list(WARNA_VALID)}


@app.get("/api/contoh")
async def daftar_contoh() -> Dict[str, List[Dict[str, str]]]:
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    ekstensi = {".jpg", ".jpeg", ".png"}
    berkas = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in ekstensi
    )
    return {
        "samples": [
            {"nama": p.name, "url": f"/samples/{quote(p.name)}"} for p in berkas
        ]
    }


@app.post("/api/ganti-latar")
async def ganti_latar(
    request: Request,
    file: UploadFile = File(...),
    metode: str = Form("MODNet"),
    warna: Optional[str] = Form(None),
    jenis_latar: Optional[str] = Form(None),
    denoise: bool = Form(True),
    morfologi: bool = Form(True),
    perbaiki_lubang: bool = Form(True),
):
    # --- validasi pilihan ---
    metode_kunci = (metode or "").strip().lower()
    metode_kanonik = METODE_VALID.get(metode_kunci)
    if metode_kanonik is None:
        raise HTTPException(
            status_code=400,
            detail="Metode tidak dikenal. Pilih MODNet, GrabCut, atau Otsu.",
        )

    warna_input = (warna or jenis_latar or "merah").strip().lower()
    if warna_input not in WARNA_VALID:
        raise HTTPException(
            status_code=400,
            detail="Warna latar tidak dikenal. Pilih merah atau biru.",
        )

    # --- validasi file ---
    mime = (file.content_type or "").split(";")[0].strip().lower()
    if mime not in ("image/jpeg", "image/png"):
        raise HTTPException(
            status_code=400,
            detail="Format file harus JPG atau PNG (image/jpeg / image/png).",
        )

    raw = await file.read(MAX_UKURAN_BYTES + 1)
    await file.close()

    if not raw:
        raise HTTPException(status_code=400, detail="File kosong. Pilih foto JPG/PNG.")
    if len(raw) > MAX_UKURAN_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File terlalu besar. Ukuran maksimum adalah 10 MB.",
        )

    img = await run_in_threadpool(_baca_gambar, raw)
    img_rgb = np.asarray(img, dtype=np.uint8)

    if metode_kanonik == "MODNet" and request.app.state.modnet is None:
        alasan = request.app.state.model_error or "model belum selesai disiapkan"
        raise HTTPException(
            status_code=503,
            detail=(
                "Model MODNet belum siap di server. "
                f"Alasan: {alasan}. Gunakan metode GrabCut atau Otsu sementara, "
                "atau restart server setelah model berhasil diunduh."
            ),
        )

    # --- proses (CPU-bound -> threadpool, model MODNet diserialkan) ---
    t0 = time.perf_counter()
    modnet = request.app.state.modnet
    device = request.app.state.device
    kunci = request.app.state.model_lock

    def _jalankan():
        model = modnet
        if metode_kanonik == "MODNet":
            with kunci:
                return pipeline.proses_foto(
                    img_rgb,
                    modnet=model,
                    metode=metode_kanonik,
                    jenis_latar=warna_input,
                    pakai_denoise=denoise,
                    pakai_morfologi=morfologi,
                    perbaiki_lubang=perbaiki_lubang,
                    device=device,
                )
        return pipeline.proses_foto(
            img_rgb,
            modnet=None,
            metode=metode_kanonik,
            jenis_latar=warna_input,
            pakai_denoise=denoise,
            pakai_morfologi=morfologi,
            perbaiki_lubang=perbaiki_lubang,
            device=device,
        )

    try:
        hasil = await run_in_threadpool(_jalankan)
    except HTTPException:
        raise
    except MemoryError as exc:
        logger.exception("Kehabisan memori saat memproses foto")
        raise HTTPException(
            status_code=500,
            detail="Foto terlalu besar untuk diproses di server. Coba foto beresolusi lebih kecil.",
        ) from exc
    except Exception as exc:
        logger.exception("Gagal memproses foto dengan metode %s", metode_kanonik)
        raise HTTPException(
            status_code=500,
            detail=(
                f"Gagal memproses foto dengan metode {metode_kanonik}. "
                "Coba lagi, gunakan metode lain, atau gunakan foto lain."
            ),
        ) from exc

    # --- encode JPG + alpha preview (di memori, tidak menyentuh disk) ---
    def _encode():
        buf = io.BytesIO()
        Image.fromarray(hasil["hasil"]).save(
            buf, format="JPEG", quality=JPEG_QUALITY, optimize=True
        )
        return buf.getvalue(), _alpha_preview_b64(hasil["alpha"])

    isi_jpg, alpha_header = await run_in_threadpool(_encode)

    total_detik = time.perf_counter() - t0
    logger.info(
        "selesai metode=%s warna=%s ukuran=%dx%d bytes=%d detik=%.2f",
        metode_kanonik,
        warna_input,
        img_rgb.shape[1],
        img_rgb.shape[0],
        len(raw),
        total_detik,
    )

    return Response(
        content=isi_jpg,
        media_type="image/jpeg",
        headers={
            "X-Process-Time": f"{total_detik:.2f}",
            "X-Metode": metode_kanonik,
            "X-Alpha-Preview": alpha_header,
            "Content-Disposition": (
                f'attachment; filename="hasil_{warna_input}_{metode_kanonik.lower()}.jpg"'
            ),
            "Cache-Control": "no-store",
        },
    )


# ---------------------------------------------------------------------------
# Static: foto contoh + frontend (satu service)
# ---------------------------------------------------------------------------
if SAMPLES_DIR.is_dir():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")

if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:  # pragma: no cover - hanya bila folder frontend belum dibuat
    @app.get("/")
    async def tanpa_frontend() -> Dict[str, str]:
        return {"detail": "Folder frontend/ belum tersedia. Lihat README.md."}
