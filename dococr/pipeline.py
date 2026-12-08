"""End-to-end pipeline: detect page -> rectify -> (low-light, shadow in a chosen order) -> OCR."""
import time

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from . import lowlight, perspective, shadow
from .common import cer, imread, ocr, to_gray01, to_u8


def rectify(img, mode, gt_corners=None, weights=None, ablate=None):
    """mode: "none", "gt", "P1", "P2", "fusion". Returns (image, info).

    A failed detector falls back to the original photo (the proposal's failure rule).
    """
    info = {"detected": None, "corner_err": None}
    if mode == "none":
        return img, info
    if mode == "gt":
        return perspective.warp_to_a4(img, np.array(gt_corners)), info
    quad, _ = perspective.detect(img, method=mode, weights=weights, ablate=ablate)
    if quad is None:
        info["detected"] = False
        return img, info
    info["detected"] = True
    if gt_corners is not None:
        info["corner_err"] = perspective.corner_error(quad, np.array(gt_corners), img.shape)
    return perspective.warp_to_a4(img, quad), info


def apply_steps(img, steps):
    """steps: list of ("shadow", kwargs) or ("lowlight", kwargs). Returns float gray in [0, 1]."""
    cur = img
    for kind, kw in steps:
        if cur.dtype != np.uint8:
            cur = to_u8(cur)
        if kind == "shadow":
            cur, _ = shadow.remove_shadow(cur, **kw)
        elif kind == "lowlight":
            cur, _ = lowlight.enhance(cur, **kw)
        else:
            raise ValueError(kind)
    return to_gray01(cur) if cur.dtype == np.uint8 else cur


def affine_fit_metrics(out01, ref01):
    """PSNR / SSIM against the aligned well-lit reference after a global affine intensity fit."""
    a = np.vstack([out01.ravel(), np.ones(out01.size)]).T
    coef, *_ = np.linalg.lstsq(a, ref01.ravel(), rcond=None)
    fit = np.clip(coef[0] * out01 + coef[1], 0, 1)
    return (float(peak_signal_noise_ratio(ref01, fit, data_range=1.0)),
            float(structural_similarity(ref01, fit, data_range=1.0)))


def run_task(task):
    """Worker: one photo through one pipeline spec. Returns a flat result dict."""
    root, entry, spec = task["root"], task["entry"], task["spec"]
    if task.get("edge"):                     # per-dataset edge front-end of the page detector
        perspective.EDGE.update(task["edge"])
    img = imread(f"{root}/{entry['file']}")
    t0 = time.perf_counter()
    rect, info = rectify(img, spec.get("rect", "gt"), entry.get("corners"), spec.get("weights"),
                         spec.get("ablate"))
    out = apply_steps(rect, spec.get("steps", []))
    elapsed = time.perf_counter() - t0
    res = dict(file=entry["file"], page=entry["page"], cond=entry["cond"], name=spec["name"],
               time=elapsed, detected=info["detected"], corner_err=info["corner_err"])
    if spec.get("ocr", True):
        res["cer"] = cer(ocr(to_u8(out)), entry["transcript"])
    if spec.get("quality") and entry.get("ref"):
        ref = imread(f"{root}/{entry['ref']}")
        ref_r, _ = rectify(ref, "gt", entry["corners"])
        res["psnr"], res["ssim"] = affine_fit_metrics(out, to_gray01(ref_r))
    return res
