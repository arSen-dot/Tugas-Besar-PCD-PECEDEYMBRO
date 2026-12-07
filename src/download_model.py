"""Unduh repo + checkpoint MODNet bila belum ada di `models/`.

Dipakai `app.py` dan `evaluate.py`. Checkpoint TIDAK di-commit ke Git
(lihat `.gitignore`) — diunduh sekali saat pertama jalan, persis
logika sel 1 notebook.
"""
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODNET_DIR = ROOT / "models" / "MODNet"
CKPT = ROOT / "models" / "modnet_photographic_portrait_matting.ckpt"
CKPT_FOLDER_URL = "https://drive.google.com/drive/folders/1umYmlCulvIFNaqPjwod1SayFmSRHziyR"
MODNET_REPO = "https://github.com/ZHKKKe/MODNet.git"


def ensure_modnet():
    """Pastikan repo MODNet + checkpoint ada. Kembalikan (modnet_dir, ckpt_path)."""
    if not MODNET_DIR.is_dir():
        print(f"Mengunduh repo MODNet ke {MODNET_DIR} ...")
        subprocess.check_call(
            ["git", "clone", "--depth", "1", MODNET_REPO, str(MODNET_DIR)]
        )
    if not CKPT.exists():
        print(f"Mengunduh checkpoint MODNet ke {CKPT} ...")
        import gdown

        tmp = ROOT / "models" / "_ckpt_download"
        gdown.download_folder(CKPT_FOLDER_URL, output=str(tmp), quiet=True, use_cookies=False)
        src = tmp / "modnet_photographic_portrait_matting.ckpt"
        if not src.exists():
            raise FileNotFoundError(
                "checkpoint tidak ditemukan di folder unduhan. "
                "Unduh manual dari folder Drive resmi MODNet lalu simpan sebagai "
                "models/modnet_photographic_portrait_matting.ckpt"
            )
        os.replace(src, CKPT)
        shutil.rmtree(tmp, ignore_errors=True)
    return MODNET_DIR, CKPT


if __name__ == "__main__":
    d, c = ensure_modnet()
    print("MODNet siap:", d)
    print("Checkpoint:", c)
