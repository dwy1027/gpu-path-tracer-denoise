from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter

from .io import auto_exposure, reinhard


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    err = mse(a, b)
    if err <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((data_range ** 2) / err))


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """Mean SSIM over channels using an 8x8 uniform window."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        a = a[..., None]
        b = b[..., None]
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    scores = []
    win = 8
    for c in range(a.shape[2]):
        x = a[..., c]
        y = b[..., c]
        mu_x = uniform_filter(x, win)
        mu_y = uniform_filter(y, win)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y
        sigma_x2 = uniform_filter(x * x, win) - mu_x2
        sigma_y2 = uniform_filter(y * y, win) - mu_y2
        sigma_xy = uniform_filter(x * y, win) - mu_xy
        num = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        scores.append(np.mean(num / np.maximum(den, 1e-12)))
    return float(np.mean(scores))


def tonemap_pair(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    exposure = auto_exposure(ref)
    return reinhard(pred, exposure), reinhard(ref, exposure), exposure


def evaluate_pair(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred_t, ref_t, exposure = tonemap_pair(pred, ref)
    return {
        "psnr": psnr(pred_t, ref_t),
        "ssim": ssim(pred_t, ref_t),
        "exposure": exposure,
        "psnr_linear": psnr(np.clip(pred, 0, None), np.clip(ref, 0, None), data_range=max(float(ref.max()), 1.0)),
    }
