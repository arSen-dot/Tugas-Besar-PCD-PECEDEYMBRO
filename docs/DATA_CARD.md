# Data Card — PPM-100 dan P3M-10k

Dokumen ini merangkum data yang dipakai kelompok **PECEDEYMBRO** pada proyek
Penggantian Latar Foto Formal Otomatis (Tugas Besar PCD, IF25-40410).
Semua data adalah **data sekunder**; kelompok tidak mengumpulkan atau
menganotasi ulang citra. Kontribusi primer kelompok adalah keluaran pengolahan
citra (foto hasil ganti latar) dan nilai evaluasinya.

## 1. Motivasi

- **Domain masalah:** penggantian latar belakang foto formal (pas foto) secara
  otomatis, misalnya untuk latar merah atau biru.
- **Mengapa data ini:** dibutuhkan pasangan citra portrait dan *alpha matte*
  (ground truth) untuk mengevaluasi kualitas matting secara kuantitatif.
  PPM-100 dan P3M-10k menyediakan pasangan tersebut dengan lisensi yang jelas.
- **Siapa yang membuat data:** pihak ketiga (peneliti MODNet dan P3M-Net);
  kelompok hanya mengunduh dan memakainya.

## 2. Komposisi

### PPM-100

| Aspek | Keterangan |
| --- | --- |
| Jumlah | 100 citra portrait + 100 alpha matte |
| Resolusi | 1080p hingga 4k |
| Variasi | Setengah/utuh badan, berbagai pose, latar alami asli |
| Format | Citra `.jpg`; alpha matte `.jpg` grayscale dengan nama file sama |
| Struktur | `image/<nama>.jpg` dan `matte/<nama>.jpg` |

### P3M-10k

| Aspek | Keterangan |
| --- | --- |
| Jumlah | 10.421 citra + alpha matte |
| Pembagian | 9.421 latih; 1.000 uji = 500 `P3M-500-P` + 500 `P3M-500-NP` |
| Privasi | Wajah pada data latih dan `P3M-500-P` di-blur; `P3M-500-NP` tidak di-blur |
| Format | Citra `.jpg`; alpha matte `.png` |
| Struktur yang dipakai | `validation/P3M-500-NP/original_image/` dan `validation/P3M-500-NP/mask/` |

## 3. Proses pengumpulan dan anotasi

- **PPM-100:** foto portrait diambil dari Flickr dengan lisensi Flickr Creative
  Commons; alpha matte dianotasi manual dan diperiksa (*fine annotation*).
- **P3M-10k:** citra portrait nyata dengan alpha matte yang dianotasi pihak
  pembuat dataset; wajah di-blur untuk menjaga privasi subjek.
- **Kelompok tidak melakukan anotasi ulang.** Ground truth yang dipakai adalah
  alpha matte bawaan dataset.
- **Trimap** untuk metrik SAD/MSE/MAD diturunkan otomatis dari alpha GT:
  piksel `0 < alpha < 1` di-dilate 15 px sebagai daerah *unknown*,
  `alpha >= 0,99` sebagai *foreground*, sisanya *background*.

## 4. Pra-pemrosesan yang diterapkan

1. Resize ke ukuran kerja **512×512** (citra dan alpha GT).
2. Normalisasi mean 0,5 dan std 0,5 (di dalam transform MODNet).
3. Denoise ringan Gaussian blur 3×3 sebelum matting (bagian dari Ablasi 2
   bila dimatikan).
4. Padding/penyesuaian ukuran kelipatan 32 mengikuti aturan inferensi resmi
   MODNet.

## 5. Pembagian data

| Keperluan | Data | Jumlah |
| --- | --- | --- |
| Evaluasi utama | PPM-100 | 20 citra pertama (`--n 20`, hasil sementara) atau 100 citra (`--n 100`, angka final) |
| Evaluasi tambahan | P3M-500-NP | `--n 20` (opsional) |
| Demo | 4 foto dari PPM-100 | `data/samples/` |
| Latih model | — | Tidak ada pelatihan; memakai checkpoint pralatih MODNet |

Urutan data uji tetap (seed 42) sehingga hasil dapat direproduksi.

## 6. Keterbatasan dan catatan kualitas

- Alpha matte PPM-100 disimpan sebagai JPG sehingga tepinya sedikit terkompresi.
- P3M-10k latih memakai wajah di-blur; model pralatih MODNet dilatih pada data
  lain, bukan pada P3M-10k.
- Foto PPM-100 berasal dari Flickr dengan latar alami, bukan latar studio;
  kondisi ini tidak selalu sama dengan pas foto formal.
- Dataset tidak mencakup foto formal anggota kelompok.

## 7. Distribusi dan lisensi

- **PPM-100:** foto asli dari Flickr (Flickr Creative Commons); alpha matte
  CC BY-NC-SA 4.0. Sumber: <https://github.com/ZHKKKe/PPM>.
- **P3M-10k:** MIT. Sumber: <https://github.com/ViTAE-Transformer/P3M-Net>
  (perlu menyetujui perjanjian rilis dataset).
- Dataset lengkap **tidak di-commit** ke repo; hanya dokumentasi, skrip unduh,
  dan 4 foto sampel di `data/samples/` yang disertakan atribusinya.
- Penggunaan untuk publikasi atau produk komersial harus memeriksa kembali
  ketentuan lisensi masing-masing dataset (khususnya CC BY-NC-SA 4.0 untuk
  alpha matte PPM-100).

## 8. Pemeliharaan

- Dokumen ini dikelola oleh peran **Data Engineer & Annotator** dan ditinjau
  bersama **Project Lead**.
- Perbarui bila ada perubahan data, jumlah citra, atau sumber/lisensi.
- Pertanyaan: lihat kontak kelompok pada laporan akhir.

## 9. Sitasi

```bibtex
@inproceedings{ke2022modnet,
  author    = {Zhanghan Ke and Jiayu Sun and Kaican Li and Qiong Yan and Rynson W. H. Lau},
  title     = {MODNet: Real-Time Trimap-Free Portrait Matting via Objective Decomposition},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {36},
  number    = {1},
  pages     = {1140--1147},
  year      = {2022}
}

@article{ma2023p3m,
  author  = {Shuailei Ma and Yuefeng Wang and Ying Wei and Peihao Wang and Fan Yang and
             Yijie Zhang and Shanze Wang and Yefan Tian and Linlong Xu and Yuchao Zheng and
             others},
  title   = {Rethinking Portrait Matting with Privacy Preserving},
  journal = {International Journal of Computer Vision},
  volume  = {131},
  pages   = {2172--2197},
  year    = {2023}
}
```
