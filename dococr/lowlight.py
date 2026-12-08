"""Low-light enhancement (Section 5.3 of the proposal).

L1: CLAHE on luminance.   L2: LIME-style, T = smoothed max channel, J = I / (T^gamma + eps).
Denoising after brightening: uniform Non-Local Means, or ours, gain-aware NLM
    J_D = (1 - beta) * J_weak + beta * J_strong,   beta = (1 - e) * g_hat
with e an edge map and g_hat the normalized local gain. Noise is estimated from the image
itself (wavelet MAD); no clean reference is used.
"""
import cv2
import numpy as np
from skimage.restoration import estimate_sigma

EPS = 0.02


def luminance(img):
    """BGR uint8 -> float32 luminance in [0, 1]."""
    if img.ndim == 2:
        return img.astype(np.float32) / 255.0
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def clahe(img, clip=3.0, tile=8):
    y = (luminance(img) * 255).astype(np.uint8)
    out = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(y)
    return out.astype(np.float32) / 255.0


def lime_illumination(img, sigma_frac=0.02):
    """Illumination map: max over channels, then edge-aware smoothing on a small copy."""
    if img.ndim == 3:
        t0 = img.max(axis=2).astype(np.float32) / 255.0
    else:
        t0 = img.astype(np.float32) / 255.0
    h, w = t0.shape
    scale = 480.0 / max(h, w)
    small = cv2.resize(t0, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    # closing removes the dark text so the map follows paper brightness, then smooth
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, k)
    s = max(3.0, sigma_frac * max(small.shape))
    small = cv2.GaussianBlur(small, (0, 0), s)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def lime(img, gamma=0.8):
    y = luminance(img)
    t = lime_illumination(img)
    j = y / (np.power(np.maximum(t, 1e-3), gamma) + EPS)
    return np.clip(j, 0, 1).astype(np.float32)


def noise_sigma(y01):
    """Reference-free noise estimate (wavelet MAD) on the 0..255 scale."""
    return float(estimate_sigma(y01, channel_axis=None)) * 255.0


def nlm(y01, h):
    if h <= 0.5:
        return y01
    out = cv2.fastNlMeansDenoising((np.clip(y01, 0, 1) * 255).astype(np.uint8), None, h=float(h),
                                   templateWindowSize=5, searchWindowSize=15)
    return out.astype(np.float32) / 255.0


def edge_map(y01):
    """Edge strength in [0, 1] after light pre-smoothing, slightly dilated to protect strokes."""
    g = cv2.GaussianBlur(y01, (0, 0), 1.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ref = np.percentile(mag, 99) + 1e-6
    e = np.clip(mag / ref, 0, 1)
    e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return cv2.GaussianBlur(e, (0, 0), 1.0)


def enhance(img, method="lime", denoise="none", clip=3.0, gamma=0.8, k_uniform=1.0,
            k_weak=0.6, k_strong=1.6, g0=4.0, bypass_gain=1.25):
    """Return (J, info). method in {none, clahe, lime}; denoise in {none, nlm, gain, pre}.

    "pre" = uniform NLM before enhancement (ablation). k_* multiply the estimated noise sigma.
    """
    y = luminance(img)
    info = {}
    src = img
    if denoise == "pre" and method != "none":
        s_in = noise_sigma(y)
        y_d = nlm(y, k_uniform * s_in)
        src = (y_d * 255).astype(np.uint8)
        y = y_d
    if method == "none":
        j = y
    elif method == "clahe":
        j = clahe(src, clip=clip)
    elif method == "lime":
        j = lime(src, gamma=gamma)
    else:
        raise ValueError(method)
    gain = j / np.maximum(y, EPS)
    med_gain = float(np.median(gain))
    info["median_gain"] = med_gain
    if denoise in ("none", "pre") or method == "none":
        return j, info
    if med_gain < bypass_gain:           # well-lit input: do nothing (bypass)
        info["bypass"] = True
        return j, info
    sigma = noise_sigma(j)
    info["sigma"] = sigma
    if denoise == "nlm":
        return nlm(j, k_uniform * sigma), info
    if denoise == "gain":
        g_s = cv2.GaussianBlur(gain, (0, 0), 3.0)
        g_hat = np.clip((g_s - 1.0) / (g0 - 1.0), 0, 1)
        e = edge_map(nlm(j, k_weak * sigma))
        beta = (1.0 - e) * g_hat
        j_weak = nlm(j, k_weak * sigma)
        j_strong = nlm(j, k_strong * sigma)
        info["beta_mean"] = float(beta.mean())
        return ((1 - beta) * j_weak + beta * j_strong).astype(np.float32), info
    raise ValueError(denoise)
