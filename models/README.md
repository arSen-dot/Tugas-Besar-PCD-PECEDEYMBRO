# models/

Folder ini **kosong di Git** (di-ignore). Isinya dibuat otomatis saat
pertama menjalankan `app.py` / `evaluate.py` / `src/download_model.py`:

- `MODNet/` — clone repo resmi https://github.com/ZHKKKe/MODNet (Apache-2.0)
- `modnet_photographic_portrait_matting.ckpt` — checkpoint ±26 MB dari
  folder Drive resmi MODNet

Cara manual (bila auto-download gagal):

1. Clone repo MODNet ke folder ini sebagai `models/MODNet/`
2. Unduh `modnet_photographic_portrait_matting.ckpt` dari folder Drive
   https://drive.google.com/drive/folders/1umYmlCulvIFNaqPjwod1SayFmSRHziyR
3. Simpan sebagai `models/modnet_photographic_portrait_matting.ckpt`
