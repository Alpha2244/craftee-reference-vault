"""Pixel-level measurements (no AI): real colours, caption detection, palettes.

Model-written hex colours are guesses (a skin colour of #f5f5f5, for example). These functions read the actual
pixels so the 3D pipeline can match the real look.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


def _rgb(path: str):
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"))
    except OSError:
        return None


def hex_of(rgb) -> str:
    r, g, b = [int(max(0, min(255, round(v)))) for v in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def caption_mask(arr: np.ndarray) -> np.ndarray:
    """True where a pixel looks like burned-in caption text: pure white, or the caption green."""
    r, g, b = arr[..., 0].astype(int), arr[..., 1].astype(int), arr[..., 2].astype(int)
    white = (r > 232) & (g > 232) & (b > 232)
    green = (g > 190) & (r < 150) & (b < 150) & (g - r > 70)
    return white | green


def caption_fraction(path: str, box=None) -> float:
    """Share of the (box) area covered by caption-like pixels. Lower = cleaner reference picture."""
    arr = _rgb(path)
    if arr is None:
        return 1.0
    if box:
        h, w = arr.shape[:2]
        y0, x0, y1, x1 = box
        arr = arr[int(y0 / 1000 * h):max(int(y1 / 1000 * h), 1), int(x0 / 1000 * w):max(int(x1 / 1000 * w), 1)]
    if arr.size == 0:
        return 1.0
    return float(caption_mask(arr).mean())


def _median_color(arr: np.ndarray, region, mask: np.ndarray | None = None):
    h, w = arr.shape[:2]
    y0, y1 = int(region[0] * h), max(int(region[1] * h), int(region[0] * h) + 1)
    x0, x1 = int(region[2] * w), max(int(region[3] * w), int(region[2] * w) + 1)
    patch = arr[y0:y1, x0:x1].reshape(-1, 3)
    if mask is not None:
        keep = ~mask[y0:y1, x0:x1].reshape(-1)
        if keep.sum() >= 12:
            patch = patch[keep]
    if len(patch) == 0:
        return None
    return np.median(patch, axis=0)


def region_pixels(frame_path: str, box, inner=(0.15, 0.85), limit: int = 3000):
    """Pixels inside a box (central part of the width, caption pixels removed) with their relative height 0=top..1=bottom."""
    full = _rgb(frame_path)
    if full is None or not box:
        return None, None
    H, W = full.shape[:2]
    y0, x0, y1, x1 = box
    bw = x1 - x0
    xa, xb = x0 + bw * inner[0], x0 + bw * inner[1]
    arr = full[int(y0 / 1000 * H):int(y1 / 1000 * H), int(xa / 1000 * W):int(xb / 1000 * W)]
    if arr.shape[0] < 12 or arr.shape[1] < 6:
        return None, None
    cap = caption_mask(arr)
    ys = np.repeat(np.linspace(0, 1, arr.shape[0])[:, None], arr.shape[1], axis=1)
    keep = ~cap
    px, yy = arr[keep].reshape(-1, 3), ys[keep].ravel()
    if len(px) > limit:
        idx = np.random.default_rng(1).choice(len(px), limit, replace=False)
        px, yy = px[idx], yy[idx]
    return (px, yy) if len(px) >= 50 else (None, None)


def cluster_palette(pixel_sets: list, k: int = 6):
    """pixel_sets = [(px, ys), ...] -> [{hex, share, y_mean}] sorted by share. Real colours from real pixels.

    y_mean says where on the character the colour sits (0 = top of box, 1 = bottom) so hair / top / legs can be told apart.
    """
    import cv2
    sets = [s for s in pixel_sets if s and s[0] is not None]
    if not sets:
        return []
    px = np.concatenate([s[0] for s in sets]).astype(np.float32)
    ys = np.concatenate([s[1] for s in sets])
    k = min(k, len(px))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    out = []
    for i in range(k):
        m = labels == i
        if m.sum() == 0:
            continue
        out.append({"hex": hex_of(centers[i]), "share": round(float(m.mean()), 3), "y_mean": round(float(ys[m].mean()), 2)})
    return sorted(out, key=lambda d: -d["share"])


def palette(paths: list[str], k: int = 8, size=(96, 170)):
    """Dominant colours across frames (k-means on pixels, caption pixels removed). Returns [(hex, share)]."""
    import cv2
    samples = []
    for p in paths:
        arr = _rgb(p)
        if arr is None:
            continue
        arr = np.asarray(Image.fromarray(arr).resize(size))
        px = arr[~caption_mask(arr)].reshape(-1, 3)
        if len(px):
            samples.append(px)
    if not samples:
        return []
    data = np.concatenate(samples).astype(np.float32)
    if len(data) > 40000:
        data = data[np.random.default_rng(0).choice(len(data), 40000, replace=False)]
    k = min(k, len(data))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k) / len(labels)
    order = np.argsort(-counts)
    return [(hex_of(centers[i]), round(float(counts[i]), 3)) for i in order]
