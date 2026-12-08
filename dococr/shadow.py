"""Shadow removal (Section 5.1 of the proposal).

S1: grayscale closing -> background B.      S2: high-percentile tiles + interpolation -> B.
Both normalize J = clip(c * I / max(B, eps)).  Sauvola binarization is the OCR comparator.
Ours: window from the text scale, w = odd(clip(alpha * h_hat, w_min, w_max)), h_hat = median
text-component height after a provisional threshold.
"""
import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from .common import to_gray01

C_TARGET = 0.95
EPS = 0.05


def _odd(x):
    x = int(round(x))
    return x if x % 2 == 1 else x + 1


def normalize(gray, bg):
    return np.clip(C_TARGET * gray / np.maximum(bg, EPS), 0.0, 1.0).astype(np.float32)


def background_closing(gray, w):
    """S1: closing removes dark strokes narrower than w; light smoothing removes blockiness."""
    w = _odd(w)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    s = _odd(max(3, w // 2))
    return cv2.blur(bg, (s, s))


def background_percentile(gray, tile, q=90):
    """S2: q-th percentile in half-overlapping tiles, bilinearly interpolated to full size."""
    tile = max(8, int(tile))
    step = max(4, tile // 2)
    h, w = gray.shape
    pad = tile // 2
    g = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    ys = np.arange(0, h + 1, step)
    xs = np.arange(0, w + 1, step)
    grid = np.empty((len(ys), len(xs)), np.float32)
    for i, y in enumerate(ys):
        rows = g[y:y + tile]
        for j, x in enumerate(xs):
            grid[i, j] = np.percentile(rows[:, x:x + tile], q)
    # grid sample (i, j) sits at pixel (ys[i], xs[j]); map with an affine resize
    m = np.float32([[1.0 / step, 0, 0], [0, 1.0 / step, 0]])
    return cv2.warpAffine(grid, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def estimate_text_height(gray, min_components=30):
    """Median height of plausible text components after a provisional local threshold.

    Rules, very large regions and tiny specks are filtered out. Returns None when too few
    plausible components remain (the caller then falls back to the fixed window).
    """
    g8 = (gray * 255).astype(np.uint8)
    binary = cv2.adaptiveThreshold(g8, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    w, h, area = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    ok = (h >= 6) & (h <= 120) & (w <= 4 * h) & (w >= 0.15 * h) & (area >= 12) & (area >= 0.12 * w * h)
    if ok.sum() < min_components:
        return None
    return float(np.median(h[ok]))


def remove_shadow(img, method="S1", w=25, alpha=None, w_min=7, w_max=151):
    """Return (J, info). method in {"none", "S1", "S2", "sauvola"}.

    alpha=None -> fixed window w. alpha given -> text-scale window (ours); falls back to w.
    """
    gray = to_gray01(img)
    info = {"h_hat": None, "w": None}
    if method == "none":
        return gray, info
    if method == "sauvola":
        t = threshold_sauvola(gray, window_size=_odd(w), k=0.2)
        return (gray > t).astype(np.float32), info
    win = w
    if alpha is not None:
        h_hat = estimate_text_height(gray)
        info["h_hat"] = h_hat
        if h_hat is not None:
            win = float(np.clip(alpha * h_hat, w_min, w_max))
    info["w"] = win
    if method == "S1":
        bg = background_closing(gray, win)
    elif method == "S2":
        bg = background_percentile(gray, win)
    else:
        raise ValueError(method)
    info["bg"] = bg
    return normalize(gray, bg), info
