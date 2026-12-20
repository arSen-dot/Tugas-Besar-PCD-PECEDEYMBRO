# data/

Dataset **tidak di-commit** ke repo ini karena ukuran dan lisensinya. Semua data
bersifat **sekunder** (dibuat dan dipublikasikan pihak lain); yang menjadi hasil
primer kelompok adalah keluaran pengolahan citra dan nilai evaluasinya.

## Ringkasan dataset

| Dataset | Peran di proyek | Jumlah citra | Anotasi | Lisensi | Sumber |
| --- | --- | --- | --- | --- | --- |
| **PPM-100** | Data uji + demo | 100 citra portrait resolusi tinggi (1080p–4k) | Alpha matte (JPG grayscale) | Foto: Flickr Creative Commons; alpha matte: CC BY-NC-SA 4.0 | <https://github.com/ZHKKKe/PPM> |
| **P3M-10k** | Data utama | 10.421 citra (9.421 latih, 500 `P3M-500-P`, 500 `P3M-500-NP`) | Alpha matte (PNG) | MIT | <https://github.com/ViTAE-Transformer/P3M-Net> |

## PPM-100

- 100 foto portrait dengan latar alami dan alpha matte yang dianotasi manual
  (fine annotation). Variasi: setengah badan, seluruh badan, dan berbagai pose.
- Foto asli berasal dari Flickr dan mengikuti lisensi Flickr Creative Commons;
  alpha matte dirilis dengan **CC BY-NC-SA 4.0**.
- Unduh dari Google Drive: <https://drive.google.com/file/d/1JUx-EPoV9QAhQgmW0AyOen-xKQUzZia->.
  Ekstrak sehingga strukturnya menjadi:

```
data/PPM-100/
├── image/<nama>.jpg
└── matte/<nama>.jpg    # alpha matte grayscale, nama file sama dengan citra
```

- Catatan: alpha matte disimpan sebagai JPG sehingga mengalami kompresi ringan;
  tepi ground truth bisa sedikit ber-noise. Ini keterbatasan data, bukan bug pipeline.

## P3M-10k

- 10.421 citra portrait nyata beserta alpha matte, dibagi menjadi 9.421 citra latih
  dan 1.000 citra uji (`P3M-500-P` dan `P3M-500-NP`, masing-masing 500).
- `P3M-500-P`: wajah di-blur untuk menjaga privasi orang di dalam foto.
- `P3M-500-NP`: foto publik (tanpa blur wajah), dipakai untuk demo foto formal.
- Lisensi **MIT**. Unduh dari <https://github.com/ViTAE-Transformer/P3M-Net>
  (perlu menyetujui perjanjian rilis dataset di halaman repo). Ekstrak ke
  `data/P3M-10k/`; pipeline memakai `validation/P3M-500-NP/`:

```
data/P3M-10k/validation/P3M-500-NP/
├── original_image/<nama>.jpg
└── mask/<nama>.png     # alpha matte
```

## Cara memakai di proyek

```powershell
# Evaluasi PPM-100 (default, 20 citra pertama; --n 100 untuk seluruh PPM-100)
python evaluate.py --data data/PPM-100 --n 20

# Evaluasi P3M-500-NP
python evaluate.py --p3m data/P3M-10k --n 20
```

- Ukuran kerja evaluasi **512×512**; normalisasi mean/std 0,5 dilakukan di dalam
  transform MODNet; denoise Gaussian 3×3 diterapkan sebelum matting.
- **Ground truth** berasal dari alpha matte dataset (tidak dianotasi ulang oleh
  kelompok). Trimap untuk metrik SAD/MSE/MAD diturunkan dari alpha GT: piksel
  `0 < alpha < 1` di-dilate 15 px sebagai daerah *unknown*, `alpha >= 0,99`
  sebagai *foreground*, sisanya *background*.
- Pembagian data uji: 20 citra pertama PPM-100 (default `evaluate.py --n 20`,
  urutan tetap, seed 42) atau 100 citra untuk angka final laporan.

## Etika dan lisensi

- Jangan meng-commit dataset lengkap ke repo; cukup dokumentasi dan skrip unduh.
- `data/samples/` hanya berisi maksimal 4–5 foto demo dari PPM-100 (lihat
  `data/samples/README.md` untuk atribusi). Jangan menaruh foto formal anggota
  kelompok tanpa izin pemilik foto.
- Sitasi wajib bila memakai data ini (lihat `docs/DATA_CARD.md`).

## Referensi

- Z. Ke, J. Sun, K. Li, Q. Yan, and R. W. H. Lau, "MODNet: Real-Time Trimap-Free
  Portrait Matting via Objective Decomposition," *AAAI*, vol. 36, no. 1,
  pp. 1140–1147, 2022.
- S. Ma et al., "Rethinking Portrait Matting with Privacy Preserving,"
  *International Journal of Computer Vision*, vol. 131, pp. 2172–2197, 2023.
