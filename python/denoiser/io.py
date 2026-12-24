from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_pfm(path: str | Path) -> np.ndarray:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.readline().decode("ascii").strip()
        if magic not in ("PF", "Pf"):
            raise ValueError(f"not a PFM file: {path}")
        width, height = map(int, f.readline().decode("ascii").split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        channels = 3 if magic == "PF" else 1
        data = np.fromfile(f, dtype=endian + "f4")
        expected = width * height * channels
        if data.size != expected:
            raise ValueError(f"truncated PFM {path}: {data.size} vs {expected}")
        img = data.reshape((height, width, channels))
        img = np.flipud(img)
        if channels == 1:
            img = np.repeat(img, 3, axis=2)
        return np.ascontiguousarray(img.astype(np.float32))


def write_pfm(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    img = np.asarray(img, dtype=np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("PFM writer expects HxWx3")
    height, width, _ = img.shape
    with path.open("wb") as f:
        f.write(f"PF\n{width} {height}\n-1.0\n".encode("ascii"))
        np.flipud(img).astype("<f4").tofile(f)


def luminance(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def auto_exposure(img: np.ndarray) -> float:
    lum = luminance(np.maximum(img, 0.0)).reshape(-1)
    p = float(np.percentile(lum, 90.0))
    p = max(p, 1e-4)
    return 1.5 / p


def reinhard(img: np.ndarray, exposure: float) -> np.ndarray:
    x = np.maximum(img, 0.0) * exposure
    return x / (1.0 + x)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def tonemap_u8(img: np.ndarray, exposure: float) -> np.ndarray:
    srgb = linear_to_srgb(reinhard(img, exposure))
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_png(path: str | Path, img: np.ndarray, exposure: float | None = None) -> None:
    if exposure is None:
        exposure = auto_exposure(img)
    Image.fromarray(tonemap_u8(img, exposure)).save(path)


def load_aovs(prefix: str | Path) -> dict[str, np.ndarray]:
    prefix = Path(prefix)
    return {
        "color": read_pfm(str(prefix) + ".pfm"),
        "albedo": read_pfm(str(prefix) + "_albedo.pfm"),
        "normal": read_pfm(str(prefix) + "_normal.pfm"),
        "depth": read_pfm(str(prefix) + "_depth.pfm"),
    }
