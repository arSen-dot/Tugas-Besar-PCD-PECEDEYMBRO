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

### 2. Evaluasi batch dan metrik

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

## Keterbatasan (jujur)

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
