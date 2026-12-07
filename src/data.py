"""Loading dataset PPM-100 / P3M-500-NP.

Pasangan citra + alpha ground truth dihubungkan lewat nama file yang sama.
"""
import glob
import os

import numpy as np
from PIL import Image


def pasangan_ppm100(root):
    pairs = []
    for img_path in sorted(glob.glob(os.path.join(root, "image", "*.jpg"))):
        stem = os.path.basename(img_path)
        matte_path = os.path.join(root, "matte", stem)
        if os.path.exists(matte_path):
            pairs.append((img_path, matte_path))
    return pairs


def pasangan_p3m500np(root):
    img_dir = os.path.join(root, "validation", "P3M-500-NP", "original_image")
    msk_dir = os.path.join(root, "validation", "P3M-500-NP", "mask")
    pairs = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        stem = os.path.basename(img_path).rsplit(".", 1)[0]
        matte_path = os.path.join(msk_dir, stem + ".png")
        if os.path.exists(matte_path):
            pairs.append((img_path, matte_path))
    return pairs


def load_pasangan(img_path, matte_path):
    img = np.array(Image.open(img_path).convert("RGB"))
    alpha_gt = np.array(Image.open(matte_path).convert("L")).astype(np.float32) / 255.0
    assert img.shape[:2] == alpha_gt.shape, f"ukuran tidak cocok: {img.shape} vs {alpha_gt.shape}"
    return img, np.clip(alpha_gt, 0, 1)


def load_image(path):
    """Baca satu foto upload / sampel menjadi array RGB uint8."""
    return np.array(Image.open(path).convert("RGB"))
