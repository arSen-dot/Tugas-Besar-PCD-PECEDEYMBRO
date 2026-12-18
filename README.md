# PECEDEYMBRO · Penggantian Latar Foto Formal Otomatis Menggunakan MODNet

Penggantian latar foto formal secara otomatis dengan portrait matting
trimap-free **MODNet** (Ke dkk., 2022), dibandingkan dengan baseline klasik
**Otsu–morfologi** dan **GrabCut**.

Tugas Besar Pengolahan Citra Digital (IF25-40410)
Semester Ganjil 2026/2027 · Program Studi Teknik Informatika
Institut Teknologi Sumatera (ITERA)
Dosen Pengampu: Mohamad Idris, S.Si., M.Sc. (Kelas RB)

---

## Anggota Kelompok PECEDEYMBRO

| No | NIM | Nama | Peran |
| --- | --- | --- | --- |
| 1 | 124140125 | Afnan Imadurrosyad | Project Leader |
| 2 | 124140067 | Yabes Situmorang | Data Engineer & Annotator |
| 3 | 124140119 | Reksa Ariel Saputra | Computer Vision Engineer & Application Engineer |
| 4 | 124140179 | Daffa Muhamad Khadafi | Evaluation & QA Analyst |

---

## Deskripsi Singkat

1. **Pra-pemrosesan:** resize kerja 512×512, normalisasi (mean 0,5 / std 0,5
   di dalam transform MODNet), denoise ringan Gaussian blur 3×3.
2. **Metode usulan — MODNet:** semantic estimation → detail prediction →
   alpha fusion, backbone MobileNetV2, trimap-free, checkpoint
   `modnet_photographic_portrait_matting.ckpt`.
3. **Pembersihan alpha:** opening/closing morfologi 3×3 + feathering
   Gaussian σ=1,5.
4. **Perbaikan lubang alpha:** GrabCut yang di-seed dari alpha MODNet —
   hanya interior-nya dipakai sebagai lantai alpha. Ini memperbaiki kasus
   setelan gelap yang dikira latar (mis. foto `14299313536`).
5. **Compositing:** alpha blending ke latar polos merah `(210, 30, 30)`
   atau biru `(30, 80, 200)` — warna pas foto Indonesia.
6. **Baseline:** (a) Otsu–morfologi, (b) GrabCut yang diinisialisasi dari
   mask Otsu — keduanya memakai pra-pemrosesan yang sama supaya
   perbandingannya adil.

---

## Struktur Direktori

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                  # demo web (Streamlit): upload foto -> ganti latar
├── evaluate.py             # evaluasi batch + metrik -> output/*.csv
├── backend/
│   ├── __init__.py
│   └── main.py             # API FastAPI: endpoint, validasi, orkestrasi
├── frontend/
│   ├── index.html          # halaman upload + hasil (vanilla, tanpa build step)
│   ├── app.js
│   └── style.css
├── Dockerfile              # satu image, satu service (port 8000)
├── docker-compose.yml
├── .dockerignore
├── src/
│   ├── __init__.py
│   ├── pipeline.py         # MODNet, Otsu, GrabCut, pembersihan, compositing
│   ├── metrics.py          # IoU/Dice, SAD/MSE/MAD, Grad, Conn, PSNR/SSIM
│   ├── data.py             # loading pasangan PPM-100 / P3M-500-NP
│   └── download_model.py   # unduh repo + checkpoint MODNet (sekali saja)
├── notebooks/
│   └── notebook-ganti-latar-foto-formal-modnet.ipynb   # eksperimen asal
├── models/                 # kosong di Git — dibuat otomatis saat pertama jalan
├── data/
│   ├── samples/            # maks. 4-5 foto demo
│   └── README.md           # link unduh dataset
└── output/                 # hasil evaluasi (CSV)
```

---

## Dataset

Dataset **sekunder** (dibuat pihak lain); hasil primer kelompok adalah
output pengolahan + nilai evaluasinya. Dataset lengkap **tidak** ada di
repo ini — unduh sendiri, lihat `data/README.md`.

- **PPM-100** (uji + demo, 100 foto portrait + alpha matte, CC BY-NC-SA 4.0):
  https://github.com/ZHKKKe/PPM
- **P3M-10k** (utama, 10.421 citra + alpha matte, MIT):
  https://github.com/ViTAE-Transformer/P3M-Net — demo memakai
  `validation/P3M-500-NP/` karena wajahnya tidak di-blur.
- **MODNet** (model + kode, Apache-2.0): https://github.com/ZHKKKe/MODNet

Sitasi: Ke, Z., dkk. (2022). *MODNet: Real-Time Trimap-Free Portrait
Matting via Objective Decomposition*. AAAI 36(1), 1140–1147. — Ma, S.,
dkk. (2023). *Rethinking Portrait Matting with Privacy Preserving*.
IJCV 131, 2172–2197.

---

## Instalasi

Python 3.9+.

```bash
python -m venv .venv
source .venv/bin/activate
```

CPU-only (disarankan):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Windows (`cmd`): ganti `source .venv/bin/activate` dengan `.venv\Scripts\activate`.

Model + checkpoint diunduh otomatis saat pertama menjalankan aplikasi /
evaluasi (lihat `models/README.md` bila auto-download gagal).

---

## Penggunaan

### 1. Aplikasi demo (Streamlit)

```bash
python -m streamlit run app.py
```

Buka `http://localhost:8501`, upload foto portrait, pilih metode
(MODNet / GrabCut / Otsu) dan warna latar (merah / biru), lalu download
hasilnya. Foto upload tidak disimpan.

### 2. Aplikasi web (FastAPI) — satu service

API + frontend statis disajikan oleh **satu** proses FastAPI. Frontend murni
HTML/CSS/JS (tanpa build step), backend hanya validasi + orkestrasi, dan
pengolahan citra tetap memakai `src/pipeline.py` apa adanya.

```
Browser
  └─ frontend/ (upload, preview, download)
       └─ FastAPI backend/main.py (validasi, CORS, error, static)
            └─ src/pipeline.py (MODNet singleton / GrabCut / Otsu + komposit)
                 └─ JPG di memori → response image/jpeg
```

Jalankan lokal dari root repo (satu perintah per baris):

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Windows (`cmd`/PowerShell): aktivasi dengan `.venv\Scripts\activate`.
Lalu buka **http://localhost:8000**. Saat pertama start, `ensure_modnet()`
mengunduh repo MODNet + checkpoint (±26 MB) ke `models/`; proses ini bisa
memakan waktu. Kalau unduhan gagal, server tetap jalan dan endpoint MODNet
mengembalikan **503** dengan alasan yang bisa dibaca; GrabCut/Otsu tetap bisa
dipakai.

Bila `main.py` diletakkan langsung di root repo, sesuaikan perintah terakhir
menjadi `uvicorn main:app --reload --port 8000`. Letak `frontend/`, `src/`, dan
`data/samples/` tetap relatif terhadap root repo.

#### Endpoint

| Metode | Path | Keterangan |
| --- | --- | --- |
| GET | `/health` | `status`, `model_loaded`, `device`, `model_error` |
| GET | `/api/metode` | daftar metode + warna latar |
| GET | `/api/contoh` | daftar foto demo dari `data/samples/` |
| POST | `/api/ganti-latar` | multipart: `file`, `metode`, `warna`/`jenis_latar`, `denoise`, `morfologi`, `perbaiki_lubang` |
| GET | `/` | frontend (`frontend/index.html`) |

Respons sukses `POST /api/ganti-latar` adalah **image/jpeg** dengan header:

- `X-Process-Time` — waktu proses total (detik, 2 desimal)
- `X-Metode` — metode yang dipakai (`MODNet` / `GrabCut` / `Otsu`)
- `X-Alpha-Preview` — thumbnail alpha grayscale (JPEG base64, sisi maks. 256 px)
  untuk ditampilkan frontend tanpa request kedua
- `Content-Disposition` — nama file unduhan

Batas/error: file kosong atau MIME selain `image/jpeg`/`image/png` → **400**,
file > 10 MB → **413**, MODNet belum siap → **503**, gagal proses → **500**
dengan pesan manusiawi (tanpa stack trace). Foto dibaca dari memori
(`BytesIO`/temp) dan tidak disimpan permanen; tidak ada foto upload yang
ditulis ke disk aplikasi.

Contoh uji cepat:

```bash
curl -X POST http://localhost:8000/api/ganti-latar \
  -F "file=@data/samples/14299313536_ea3e61076c_o.jpg" \
  -F "metode=MODNet" \
  -F "warna=merah" \
  -o output/contoh_modnet_merah.jpg \
  -D -
```

#### CORS

Default hanya mengizinkan origin frontend lokal:
`http://localhost:3000`, `http://localhost:5173`, `http://localhost:8000`.
Jangan memakai `allow_origins=["*"]` untuk production. Tambahkan origin baru
(termasuk domain deploy) lewat env `CORS_ORIGINS`, dipisah koma:

```bash
CORS_ORIGINS="http://localhost:3000,https://domain-kamu.example" uvicorn backend.main:app --port 8000
```

Bila frontend disajikan dari origin yang sama (`http://localhost:8000`), CORS
tidak diperlukan untuk request halaman itu sendiri.

#### Docker

```bash
docker compose up --build
```

Buka `http://localhost:8000`. Compose memakai volume `modnet_models` supaya
repo + checkpoint MODNet tidak diunduh ulang setiap restart. Tanpa compose:

```bash
docker build -t pecedeymbro-web .
docker run --rm -p 8000:8000 -v pecedeymbro_models:/app/models pecedeymbro-web
```

Catatan: image memasang **torch CPU-only**. Untuk GPU, ganti base image/instalasi
torch sesuai dokumentasi PyTorch dan pastikan runtime CUDA tersedia.

### 3. Evaluasi batch dan metrik

Siapkan dataset dulu di `data/PPM-100/` (`image/` + `matte/`), lalu:

```bash
python evaluate.py --data data/PPM-100 --n 20
```

Untuk angka final laporan (seluruh PPM-100):

```bash
python evaluate.py --data data/PPM-100 --n 100 --output output
```

Hasil (`ringkasan_per_skenario.csv`, `hasil_detail.csv`) tersimpan di
`output/`. Untuk P3M-500-NP:

```bash
python evaluate.py --p3m data/P3M-10k --n 20
```

---

## Ringkasan Skenario Evaluasi

| Skenario | Deskripsi |
| --- | --- |
| **MODNet (usulan)** | Pra-pemrosesan + MODNet + morfologi + perbaikan lubang + compositing |
| **GrabCut** | Baseline: Otsu → GrabCut (5 iterasi) + morfologi |
| **Otsu** | Baseline: threshold Otsu + opening/closing 5×5 |
| **Ablasi 1** | Usulan tanpa pembersihan morfologi |
| **Ablasi 2** | Usulan tanpa pra-pemrosesan/denoise |

Target proposal: IoU ≥ 0,85 · SAD ≥ 30% lebih rendah dari baseline
terbaik · MSE ≤ 0,01 · PSNR ≥ 25 dB dan SSIM ≥ 0,90 · ≤ 10 detik/foto.

### Hasil sementara (PPM-100, N=20 @512, 5 Des 2026, dari notebook)

| Metode | IoU | Dice | SAD | MSE | PSNR | SSIM | Waktu |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MODNet | 0,9428 | 0,9692 | 1,82 | 0,0516 | 30,96 dB | 0,9792 | 0,50 dtk/foto |

Semua target lolos **kecuali MSE** (0,0516 vs target ≤ 0,01). Catatan:
MSE itu dihitung di daerah unknown trimap @512, sedangkan angka
pembanding paper (0,0098) dihitung full-resolution — bukan
apple-to-apple. Ablasi 2 (tanpa denoise) justru terbaik di semua metrik
(IoU 0,9686, MSE 0,0396, PSNR 33,27 dB): denoise merusak detail rambut.
Jalankan `evaluate.py --n 100` untuk angka final laporan.

---

## Keterbatasan

- Matte PPM-100 disimpan sebagai JPG — kompresi membuat tepi ground
  truth sedikit ber-noise.
- Wajah P3M-10k latih di-blur, jadi model tidak pernah melihat wajah
  asli saat latih — demo memakai data NP.
- Otsu gagal pada latar kompleks karena tidak memakai informasi
  semantik — itu kelemahan baseline, bukan metode usulan.
- Perbaikan lubang bergantung pada perbedaan warna setelan vs latar.
  Kalau keduanya nyaris sama, lubang bisa tersisa.
- Checkpoint MODNet dilatih pada foto portrait umum, bukan khusus
  pas foto studio.
