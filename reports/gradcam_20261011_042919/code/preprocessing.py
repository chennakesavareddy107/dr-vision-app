"""Fundus preprocessing: every step is switchable through PreprocConfig."""
import os, json, hashlib
from dataclasses import dataclass, asdict
import cv2
import numpy as np


@dataclass
class PreprocConfig:
    image_size: int = 384
    crop_border: bool = True          # remove black border around the fundus
    circular_mask: bool = True        # blank everything outside the inscribed circle
    illumination_norm: bool = True    # Ben-Graham style local-mean subtraction
    clahe: bool = False               # CLAHE on the L channel (LAB)
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    border_tol: int = 10              # gray level treated as "black background"
    graham_sigma_frac: float = 0.03   # Gaussian sigma = frac * image_size

    def key(self):
        return hashlib.md5(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:10]


def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_fundus(img, tol=10):
    """Crop to the bounding box of the retina (robust to a few noisy pixels), then pad to a square."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    h, w = mask.shape
    rows = np.where(mask.sum(1) > max(5, 0.01 * w))[0]
    cols = np.where(mask.sum(0) > max(5, 0.01 * h))[0]
    if len(rows) < 0.2 * h or len(cols) < 0.2 * w:   # failed detection -> keep original
        out = img
    else:
        out = img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = out.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=out.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = out
    return canvas


def _circle_mask(size, shrink=0.98):
    m = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(m, (size // 2, size // 2), int(size // 2 * shrink), 1, -1)
    return m.astype(bool)


def graham(img, sigma):
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 4, blur, -4, 128)


def apply_clahe(img, clip=2.0, grid=8):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def preprocess(img, cfg: PreprocConfig, return_stages=False):
    stages = {"original": img}
    x = crop_fundus(img, cfg.border_tol) if cfg.crop_border else img
    if not cfg.crop_border:  # still make it square (pad) so resizing does not distort the retina
        s = max(x.shape[:2]); c = np.zeros((s, s, 3), x.dtype)
        y0, x0 = (s - x.shape[0]) // 2, (s - x.shape[1]) // 2
        c[y0:y0 + x.shape[0], x0:x0 + x.shape[1]] = x; x = c
    stages["cropped"] = x
    interp = cv2.INTER_AREA if x.shape[0] > cfg.image_size else cv2.INTER_CUBIC
    x = cv2.resize(x, (cfg.image_size, cfg.image_size), interpolation=interp)
    stages["resized"] = x
    bg = 0
    if cfg.illumination_norm:
        x = graham(x, max(1.0, cfg.graham_sigma_frac * cfg.image_size)); bg = 128
    if cfg.clahe:
        x = apply_clahe(x, cfg.clahe_clip, cfg.clahe_grid)
    if cfg.circular_mask:
        m = _circle_mask(cfg.image_size)
        x = x.copy(); x[~m] = bg
    stages["final"] = x
    return stages if return_stages else x


def preprocess_path(path, cfg: PreprocConfig):
    return preprocess(load_rgb(path), cfg)
