"""Metrik evaluasi — port dari core/metrics.py repo P3M-Net (MIT).

Diekstrak verbatim dari notebook (sel metrik). Dipakai `evaluate.py`.
"""
import numpy as np

# --- Metrik: IoU/Dice, SAD/MSE/MAD, Grad, Conn, PSNR/SSIM ---
# SAD/MSE/MAD/Grad/Conn: port dari core/metrics.py repo P3M-Net (MIT).
from scipy.ndimage import gaussian_filter, distance_transform_edt
from skimage.measure import label, regionprops
from skimage.metrics import peak_signal_noise_ratio as psnr_fn, structural_similarity as ssim_fn

def iou_dice(pred_alpha, gt_alpha, thresh=0.5):
    pred, gt = (pred_alpha >= thresh), (gt_alpha >= thresh)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = inter / union if union else 1.0
    dice = 2 * inter / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) else 1.0
    return float(iou), float(dice)

def sad_mse_mad(predict, alpha, trimap):
    # predict & alpha: float 0..1; trimap: 0/128/255
    predict = np.copy(predict)
    pixel = float((trimap == 128).sum())
    predict[trimap == 255] = 1.
    predict[trimap == 0] = 0.
    sad = np.sum(np.abs(predict - alpha)) / 1000
    if pixel == 0:
        pixel = predict.shape[0] * predict.shape[1] - float((trimap == 255).sum()) - float((trimap == 0).sum())
    mse = np.sum((predict - alpha) ** 2) / pixel
    mad = np.sum(np.abs(predict - alpha)) / pixel
    return float(sad), float(mse), float(mad)

def gradient_error(pd, gt):
    pd_x = gaussian_filter(pd, sigma=1.4, order=[1, 0], output=np.float32)
    pd_y = gaussian_filter(pd, sigma=1.4, order=[0, 1], output=np.float32)
    gt_x = gaussian_filter(gt, sigma=1.4, order=[1, 0], output=np.float32)
    gt_y = gaussian_filter(gt, sigma=1.4, order=[0, 1], output=np.float32)
    pd_mag = np.sqrt(pd_x ** 2 + pd_y ** 2)
    gt_mag = np.sqrt(gt_x ** 2 + gt_y ** 2)
    return float(np.sum(np.square(pd_mag - gt_mag)) / 10)

def connectivity_error(pd, gt, step=0.1):
    h, w = pd.shape
    thresh_steps = np.arange(0, 1.1, step)
    l_map = -1 * np.ones((h, w), dtype=np.float32)
    for i in range(1, thresh_steps.size):
        pd_th = pd >= thresh_steps[i]
        gt_th = gt >= thresh_steps[i]
        label_image = label(pd_th & gt_th, connectivity=1)
        cc = regionprops(label_image)
        size_vec = np.array([c.area for c in cc])
        if len(size_vec) == 0:
            continue
        max_id = np.argmax(size_vec)
        coords = cc[max_id].coords
        omega = np.zeros((h, w), dtype=np.float32)
        omega[coords[:, 0], coords[:, 1]] = 1
        flag = (l_map == -1) & (omega == 0)
        l_map[flag == 1] = thresh_steps[i - 1]
        dist_maps = distance_transform_edt(omega == 0)
        dist_maps = dist_maps / dist_maps.max()
    l_map[l_map == -1] = 1
    d_pd = pd - l_map
    d_gt = gt - l_map
    phi_pd = 1 - d_pd * (d_pd >= 0.15).astype(np.float32)
    phi_gt = 1 - d_gt * (d_gt >= 0.15).astype(np.float32)
    return float(np.sum(np.abs(phi_pd - phi_gt)) / 1000)

def psnr_ssim(img_pred, img_gt):
    psnr = psnr_fn(img_gt, img_pred, data_range=255)
    ssim = ssim_fn(img_gt, img_pred, data_range=255, channel_axis=-1)
    return float(psnr), float(ssim)
