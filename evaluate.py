"""Evaluasi batch — MODNet vs baseline + ablasi (mirip sel 9 notebook).

Contoh:
    python evaluate.py --data data/PPM-100 --n 20
    python evaluate.py --data data/PPM-100 --n 100 --output output
    python evaluate.py --p3m data/P3M-10k --n 20

Hasil: output/ringkasan_per_skenario.csv dan output/hasil_detail.csv,
plus tabel dan status target proposal di terminal.
"""
import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np

from src.data import load_pasangan, pasangan_p3m500np, pasangan_ppm100
from src.download_model import ensure_modnet
from src.metrics import (
    connectivity_error,
    gradient_error,
    iou_dice,
    psnr_ssim,
    sad_mse_mad,
)
from src.pipeline import (
    bersihkan_alpha,
    denoise_ringan,
    get_device,
    grabcut_alpha,
    isi_lubang_alpha,
    komposit,
    komposit_gt,
    load_modnet,
    otsu_alpha,
    predict_alpha_modnet,
    resize_kerja,
    trimap_dari_alpha,
)

METRIK = ["IoU", "Dice", "SAD", "MSE", "MAD", "Grad", "Conn", "PSNR", "SSIM", "waktu_dtk"]
SKENARIO = ["MODNet", "GrabCut", "Otsu", "Ablasi 1", "Ablasi 2"]


def jalankan_metode(nama, img_s, agt_s, trimap, modnet, pakai_denoise=True, perbaiki_lubang=True):
    t0 = time.perf_counter()
    img_in = denoise_ringan(img_s) if (pakai_denoise and nama != "Ablasi 2") else img_s
    if nama in ("MODNet", "Ablasi 1", "Ablasi 2"):
        alpha = predict_alpha_modnet(modnet, img_in)
        if nama != "Ablasi 1":
            alpha = bersihkan_alpha(alpha)
        if perbaiki_lubang:
            alpha = isi_lubang_alpha(alpha, img_in)
    elif nama == "GrabCut":
        m_otsu = otsu_alpha(img_in)
        alpha = bersihkan_alpha(grabcut_alpha(img_in, m_otsu))
    elif nama == "Otsu":
        alpha = bersihkan_alpha(otsu_alpha(img_in))
    else:
        raise ValueError(nama)
    dt = time.perf_counter() - t0
    iou, dice = iou_dice(alpha, agt_s)
    sad, mse, mad = sad_mse_mad(alpha, agt_s, trimap)
    grad = gradient_error(alpha, agt_s)
    conn = connectivity_error(alpha, agt_s)
    komp = komposit(img_s, alpha, "merah")
    komp_gt = komposit_gt(img_s, agt_s, "merah")
    psnr, ssim = psnr_ssim(komp, komp_gt)
    return {"IoU": iou, "Dice": dice, "SAD": sad, "MSE": mse, "MAD": mad,
            "Grad": grad, "Conn": conn, "PSNR": psnr, "SSIM": ssim, "waktu_dtk": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/PPM-100", help="Folder PPM-100 (image/ + matte/)")
    ap.add_argument("--p3m", default="", help="Folder P3M-10k (pakai validation/P3M-500-NP)")
    ap.add_argument("--n", type=int, default=20, help="Jumlah citra (100 = seluruh PPM-100)")
    ap.add_argument("--output", default="output", help="Folder hasil CSV")
    ap.add_argument("--no-perbaiki-lubang", action="store_true")
    args = ap.parse_args()

    pairs = pasangan_ppm100(args.data)
    sumber = "PPM-100"
    if args.p3m:
        pairs = pasangan_p3m500np(args.p3m)
        sumber = "P3M-500-NP"
    if not pairs:
        raise SystemExit(f"Tidak ada pasangan citra+matte di {args.data}. Lihat data/README.md.")
    random.seed(42)
    pairs = pairs[: args.n]
    print(f"{sumber}: {len(pairs)} citra @512x512")

    modnet_dir, ckpt = ensure_modnet()
    modnet = load_modnet(str(ckpt), str(modnet_dir), device=get_device())
    print("MODNet siap, device:", get_device())

    hasil = {s: [] for s in SKENARIO}
    detail = []
    for idx, (ip, mp) in enumerate(pairs):
        img, agt = load_pasangan(ip, mp)
        img_s, agt_s = resize_kerja(img, agt)
        trimap = trimap_dari_alpha(agt_s)
        for s in SKENARIO:
            r = jalankan_metode(s, img_s, agt_s, trimap, modnet,
                                perbaiki_lubang=not args.no_perbaiki_lubang)
            hasil[s].append(r)
            detail.append({"file": os.path.basename(ip), "metode": s, **r})
        print(f"{idx + 1}/{len(pairs)} {os.path.basename(ip)} selesai")

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "ringkasan_per_skenario.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Metode"] + METRIK)
        w.writeheader()
        for s in SKENARIO:
            w.writerow({"Metode": s, **{m: float(np.mean([h[m] for h in hasil[s]])) for m in METRIK}})
    with open(outdir / "hasil_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "metode"] + METRIK)
        w.writeheader()
        w.writerows(detail)

    print(f"\n{'Metode':<10}" + "".join(f"{m:>9}" for m in METRIK))
    for s in SKENARIO:
        rataan = {m: float(np.mean([h[m] for h in hasil[s]])) for m in METRIK}
        print(f"{s:<10}" + "".join(f"{rataan[m]:>9.4f}" for m in METRIK))

    m = {k: float(np.mean([h[k] for h in hasil["MODNet"]])) for k in METRIK}
    sad_best = min(float(np.mean([h["SAD"] for h in hasil["GrabCut"]])),
                   float(np.mean([h["SAD"] for h in hasil["Otsu"]])))
    print("\nTarget proposal (MODNet):")
    print(f"IoU >= 0,85        : {m['IoU']:.4f}  {'LOLOS' if m['IoU'] >= 0.85 else 'BELUM'}")
    print(f"MSE <= 0,01        : {m['MSE']:.5f}  {'LOLOS' if m['MSE'] <= 0.01 else 'BELUM'}")
    print(f"SAD 30% < baseline : {m['SAD']:.2f} vs {sad_best:.2f}  {'LOLOS' if m['SAD'] <= 0.7 * sad_best else 'BELUM'}")
    print(f"PSNR >= 25 dB      : {m['PSNR']:.2f}  {'LOLOS' if m['PSNR'] >= 25 else 'BELUM'}")
    print(f"SSIM >= 0,90       : {m['SSIM']:.4f}  {'LOLOS' if m['SSIM'] >= 0.90 else 'BELUM'}")
    print(f"waktu <= 10 dtk    : {m['waktu_dtk']:.2f} dtk/foto  {'LOLOS' if m['waktu_dtk'] <= 10 else 'BELUM'}")
    print(f"\nCSV tersimpan di {outdir}/")


if __name__ == "__main__":
    main()
