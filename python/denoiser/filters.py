"""Classical Monte Carlo denoisers: joint bilateral and A-trous wavelet filter."""

from __future__ import annotations

import time

import numpy as np

from .io import luminance


def _safe_normalize(n: np.ndarray) -> np.ndarray:
    l = np.linalg.norm(n, axis=2, keepdims=True)
    return n / np.maximum(l, 1e-6)


def joint_bilateral(
    color: np.ndarray,
    albedo: np.ndarray,
    normal: np.ndarray,
    depth: np.ndarray,
    radius: int = 5,
    sigma_s: float = 3.0,
    sigma_c: float = 0.25,
    sigma_n: float = 0.15,
    sigma_z: float = 0.08,
    sigma_a: float = 0.15,
) -> np.ndarray:
    h, w, _ = color.shape
    normal = _safe_normalize(normal)
    depth_z = depth[..., 0]
    out = np.zeros_like(color)
    inv_s = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_c = 1.0 / (2.0 * sigma_c * sigma_c)
    inv_n = 1.0 / (2.0 * sigma_n * sigma_n)
    inv_z = 1.0 / (2.0 * sigma_z * sigma_z)
    inv_a = 1.0 / (2.0 * sigma_a * sigma_a)

    for y in range(h):
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        for x in range(w):
            x0 = max(0, x - radius)
            x1 = min(w, x + radius + 1)
            patch_c = color[y0:y1, x0:x1]
            patch_a = albedo[y0:y1, x0:x1]
            patch_n = normal[y0:y1, x0:x1]
            patch_z = depth_z[y0:y1, x0:x1]
            yy, xx = np.mgrid[y0:y1, x0:x1]
            ds2 = (yy - y) ** 2 + (xx - x) ** 2
            dc2 = np.sum((patch_c - color[y, x]) ** 2, axis=2)
            da2 = np.sum((patch_a - albedo[y, x]) ** 2, axis=2)
            dn = 1.0 - np.clip(np.sum(patch_n * normal[y, x], axis=2), 0.0, 1.0)
            dz2 = (patch_z - depth_z[y, x]) ** 2
            wgt = np.exp(-ds2 * inv_s - dc2 * inv_c - da2 * inv_a - (dn * dn) * inv_n - dz2 * inv_z)
            wsum = float(np.sum(wgt)) + 1e-8
            out[y, x] = np.sum(patch_c * wgt[..., None], axis=(0, 1)) / wsum
    return out


def _atrous_kernel() -> np.ndarray:
    k = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    return np.outer(k, k)


def atrous_svgf(
    color: np.ndarray,
    albedo: np.ndarray,
    normal: np.ndarray,
    depth: np.ndarray,
    iterations: int = 5,
    sigma_c: float = 0.6,
    sigma_n: float = 0.2,
    sigma_z: float = 1.0,
    sigma_a: float = 0.25,
) -> np.ndarray:
    """Single-frame SVGF-style A-trous filter guided by albedo, normal, and depth."""
    normal = _safe_normalize(normal)
    depth_z = depth[..., 0]
    lum = luminance(np.maximum(color, 0.0))
    # Demodulate albedo so filtering operates on illumination.
    demod = color / np.maximum(albedo, 1e-2)
    kernel = _atrous_kernel()
    h, w = lum.shape
    current = demod.copy()
    current_lum = luminance(np.maximum(current, 0.0))

    # Local luminance variance estimate.
    mean = current_lum
    var = np.maximum(current_lum * current_lum, 1e-6)

    offsets = [(iy, ix) for iy in range(-2, 3) for ix in range(-2, 3)]

    for it in range(iterations):
        step = 1 << it
        filtered = np.zeros_like(current)
        filtered_lum = np.zeros_like(current_lum)
        for y in range(h):
            for x in range(w):
                acc = np.zeros(3, dtype=np.float32)
                acc_l = 0.0
                wsum = 0.0
                for iy, ix in offsets:
                    yy = y + iy * step
                    xx = x + ix * step
                    if yy < 0 or yy >= h or xx < 0 or xx >= w:
                        continue
                    kw = kernel[iy + 2, ix + 2]
                    dl = abs(current_lum[y, x] - current_lum[yy, xx])
                    wc = np.exp(-dl / (sigma_c * np.sqrt(var[y, x]) + 1e-4))
                    dn = max(0.0, float(np.dot(normal[y, x], normal[yy, xx])))
                    wn = dn ** (1.0 / max(sigma_n, 1e-3))
                    dz = abs(depth_z[y, x] - depth_z[yy, xx])
                    wz = np.exp(-dz / (sigma_z * (abs(depth_z[y, x]) + 1e-2)))
                    da = np.linalg.norm(albedo[y, x] - albedo[yy, xx])
                    wa = np.exp(-da / sigma_a)
                    wgt = kw * wc * wn * wz * wa
                    acc += current[yy, xx] * wgt
                    acc_l += current_lum[yy, xx] * wgt
                    wsum += wgt
                inv = 1.0 / max(wsum, 1e-8)
                filtered[y, x] = acc * inv
                filtered_lum[y, x] = acc_l * inv
        current = filtered
        current_lum = filtered_lum
        var = var * 0.5

    return np.maximum(current * np.maximum(albedo, 1e-2), 0.0)


def denoise_classical(
    color: np.ndarray,
    albedo: np.ndarray,
    normal: np.ndarray,
    depth: np.ndarray,
    method: str = "atrous",
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if method == "bilateral":
        out = joint_bilateral(color, albedo, normal, depth)
    else:
        out = atrous_svgf(color, albedo, normal, depth)
    return out, time.perf_counter() - t0
