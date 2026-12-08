"""Shared helpers: paths, image I/O, OCR wrapper, CER, bootstrap."""
import os
import json
import re
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("OMP_THREAD_LIMIT", "1")  # one Tesseract thread per worker

import pytesseract
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_EXE):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_EXE

# Fixed OCR configuration for every experiment (Tesseract 5 LSTM, automatic page segmentation).
TESS_CONFIG = "--oem 1 --psm 3 --dpi 150 -l eng"

# Fixed A4 output size of the rectifier (150 dpi).
OUT_W, OUT_H = 1240, 1754


def imread(path):
    """Read an image as BGR uint8 (works with non-ASCII paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path, img, quality=92):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    assert ok
    buf.tofile(str(path))


def to_gray01(img):
    """BGR/gray uint8 or float -> float32 gray in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        return np.clip(img, 0, 1).astype(np.float32)
    return img.astype(np.float32) / 255.0


def to_u8(img01):
    return np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)


def normalize_text(s):
    """Whitespace rule for CER: collapse all whitespace runs to one space; keep case and punctuation."""
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", "-").replace("\u2013", "-").replace("|", "")
    return re.sub(r"\s+", " ", s).strip()


def ocr(img):
    """Run the fixed OCR on a uint8 gray/BGR image and return normalized text."""
    if img.dtype != np.uint8:
        img = to_u8(img)
    return normalize_text(pytesseract.image_to_string(img, config=TESS_CONFIG))


def cer(hyp, ref):
    """Character error rate = (sub + del + ins) / N_gt, in percent, capped at 100."""
    ref = normalize_text(ref)
    hyp = normalize_text(hyp)
    if not ref:
        return 0.0
    return min(100.0, 100.0 * Levenshtein.distance(hyp, ref) / len(ref))


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """Paired bootstrap over documents for mean(a - b). Returns (mean diff, lo95, hi95)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_manifest(split_dir):
    with open(Path(split_dir) / "manifest.json", "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
