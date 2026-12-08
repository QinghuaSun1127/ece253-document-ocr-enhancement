"""Perspective rectification (Section 5.2 of the proposal).

P1: Canny -> contours -> largest valid convex quadrilateral (approxPolyDP).
P2: Hough segments -> merge collinear -> intersections -> quadrilaterals.
Ours: pool the P1 and P2 candidates from three detection views (original gray, lightly
normalized gray, chroma) and score them with side edge support, minimum side support, area
plausibility and cross-view stability. The homography is applied once, to the original photo.
"""
import itertools

import cv2
import numpy as np

from .common import OUT_W, OUT_H

DET_SIDE = 800           # detection runs on a copy with this long side
DEFAULT_WEIGHTS = dict(w_mean=0.35, w_min=0.35, w_area=0.10, w_stab=0.20, tau=0.45)
# Geometric priors, as fractions of the frame. The defaults assume the page fills most of the
# photo; GEOM_SMALL_PAGE is for footage where the page covers only ~5-15 % of the frame.
GEOM = dict(min_area=0.12, max_area=0.98, min_side=0.15, area_lo=0.2, min_line=0.12)
GEOM_FULL_PAGE = dict(GEOM)
GEOM_SMALL_PAGE = dict(min_area=0.03, max_area=0.98, min_side=0.08, area_lo=0.06, min_line=0.07)
# GEOM is process-wide state: every worker must set the prior of its own dataset explicitly,
# because pooled worker processes are reused across datasets.


def set_geometry(**kw):
    GEOM.update(kw)


# ----------------------------------------------------------------------------- geometry
def order_quad(pts):
    """Order 4 points as TL, TR, BR, BL (image upright, page roughly portrait)."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                      # clockwise in image coords, start anywhere
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))   # top-left = smallest x + y
    return np.roll(pts, -start, axis=0)


def quad_area(q):
    return float(cv2.contourArea(np.asarray(q, np.float32)))


def is_valid_quad(q, shape):
    q = np.asarray(q, np.float32)
    h, w = shape[:2]
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return False
    a = quad_area(q) / float(h * w)
    if not (GEOM["min_area"] <= a <= GEOM["max_area"]):
        return False
    sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if sides.min() < GEOM["min_side"] * max(h, w):
        return False
    # interior angles between 45 and 135 degrees (rejects degenerate or self-crossing shapes)
    for i in range(4):
        a1, a2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cosang = np.dot(a1, a2) / (np.linalg.norm(a1) * np.linalg.norm(a2) + 1e-9)
        if abs(cosang) > 0.72:
            return False
    return True


def corner_error(q, gt, shape):
    """Mean corner distance divided by the image diagonal."""
    q, gt = order_quad(q), order_quad(gt)
    diag = float(np.hypot(shape[0], shape[1]))
    return float(np.linalg.norm(q - gt, axis=1).mean() / diag)


def warp_to_a4(img, quad, out_size=(OUT_W, OUT_H)):
    """Apply the homography once to the original photo; fixed A4 output, same interpolation."""
    q = order_quad(quad)
    w, h = out_size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    m = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


# ----------------------------------------------------------------------------- detection views
def detection_views(img):
    """Return (scale, [original gray, lightly normalized gray]) at detection resolution."""
    h, w = img.shape[:2]
    scale = DET_SIDE / float(max(h, w))
    small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    # light normalization: gamma lift driven by the median, then mild CLAHE
    med = max(np.median(gray) / 255.0, 1e-3)
    g = float(np.clip(np.log(0.5) / np.log(med), 0.35, 1.0))
    lifted = (np.power(gray / 255.0, g) * 255).astype(np.uint8)
    norm = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lifted)
    views = [gray, norm]
    if small.ndim == 3:
        # chroma view: max(R,G,B) - min(R,G,B). White paper on a tinted desk has almost no gray
        # contrast but a clear chroma step. Unlike HSV saturation it has no 1/V noise gain.
        c = small.max(axis=2).astype(np.int16) - small.min(axis=2).astype(np.int16)
        views.append(cv2.GaussianBlur(np.clip(c * CHROMA_GAIN, 0, 255).astype(np.uint8), (5, 5), 0))
    return scale, views


CHROMA_GAIN = 2            # chosen on SmartDoc development videos, as was adding the view at all
N_GRAY_VIEWS = 2


EDGE = dict(pct=97.5, floor=16.0, ratio=0.4, close=7)   # chosen on SmartDoc development videos


def edges_of(gray):
    """Canny on a text-suppressed copy (closing removes strokes, keeps the page border).

    The high threshold is a percentile of the gradient magnitude, with a floor, so that a
    white page on a light table (low contrast) still produces border edges.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (EDGE["close"], EDGE["close"]))
    g = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    dx = cv2.Sobel(g, cv2.CV_16S, 1, 0)
    dy = cv2.Sobel(g, cv2.CV_16S, 0, 1)
    mag = np.hypot(dx.astype(np.float32), dy.astype(np.float32))
    hi = max(float(np.percentile(mag, EDGE["pct"])), EDGE["floor"])
    return cv2.Canny(dx, dy, EDGE["ratio"] * hi, hi, L2gradient=True)


# ----------------------------------------------------------------------------- P1 contour
def p1_candidates(gray, top_k=5):
    e = edges_of(gray)
    e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:15]
    out = []
    for c in cnts:
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        for eps in (0.02, 0.035, 0.05):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                q = order_quad(ap.reshape(4, 2))
                if is_valid_quad(q, gray.shape):
                    out.append(q)
                break
    out.sort(key=quad_area, reverse=True)
    return out[:top_k]


# ----------------------------------------------------------------------------- P2 Hough
def _merge_lines(segs, shape, ang_tol=np.deg2rad(4), rho_tol=None):
    """Merge approximately collinear segments. Returns list of (theta, rho, total_length)."""
    h, w = shape[:2]
    rho_tol = rho_tol or 0.015 * max(h, w)
    lines = []
    for x1, y1, x2, y2 in segs:
        length = float(np.hypot(x2 - x1, y2 - y1))
        theta = np.arctan2(y2 - y1, x2 - x1) + np.pi / 2      # normal direction
        theta = theta % np.pi
        rho = x1 * np.cos(theta) + y1 * np.sin(theta)
        lines.append((theta, rho, length))
    lines.sort(key=lambda t: -t[2])
    merged = []
    for theta, rho, length in lines:
        for m in merged:
            dth = abs(theta - m[0])
            dth = min(dth, np.pi - dth)
            rho2 = rho if abs(theta - m[0]) < np.pi / 2 else -rho
            if dth < ang_tol and abs(rho2 - m[1]) < rho_tol:
                wsum = m[2] + length
                m[1] = (m[1] * m[2] + rho2 * length) / wsum
                m[2] = wsum
                break
        else:
            merged.append([theta, rho, length])
    merged.sort(key=lambda t: -t[2])
    return merged


def _intersect(l1, l2):
    a = np.array([[np.cos(l1[0]), np.sin(l1[0])], [np.cos(l2[0]), np.sin(l2[0])]])
    b = np.array([l1[1], l2[1]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, b)


def p2_candidates(gray, top_k=8, max_lines=10):
    e = edges_of(gray)
    h, w = gray.shape
    segs = cv2.HoughLinesP(e, 1, np.pi / 180, threshold=50, minLineLength=int(GEOM["min_line"] * max(h, w)),
                           maxLineGap=int(0.02 * max(h, w)))
    if segs is None:
        return []
    lines = _merge_lines(segs.reshape(-1, 4), gray.shape)[:max_lines]
    # two orientation groups: closer to horizontal lines vs closer to vertical lines
    horiz = [l for l in lines if abs(np.sin(l[0])) > 0.7]     # normal points up/down
    vert = [l for l in lines if abs(np.sin(l[0])) <= 0.7]
    cands = []
    for (h1, h2) in itertools.combinations(horiz, 2):
        for (v1, v2) in itertools.combinations(vert, 2):
            pts = [_intersect(a, b) for a in (h1, h2) for b in (v1, v2)]
            if any(p is None for p in pts):
                continue
            q = order_quad(np.array(pts))
            if (q[:, 0].min() < -0.05 * w or q[:, 0].max() > 1.05 * w or
                    q[:, 1].min() < -0.05 * h or q[:, 1].max() > 1.05 * h):
                continue
            if is_valid_quad(q, gray.shape):
                support = h1[2] + h2[2] + v1[2] + v2[2]
                peri = cv2.arcLength(q.reshape(-1, 1, 2), True)
                cands.append((min(1.0, support / peri) * np.sqrt(quad_area(q)), q))
    cands.sort(key=lambda t: -t[0])
    return [q for _, q in cands[:top_k]]


# ----------------------------------------------------------------------------- scoring / fusion
def side_support(q, edge_dil, n=60):
    """Per side: fraction of sample points (excluding the corners) lying on an edge pixel."""
    h, w = edge_dil.shape
    out = []
    t = np.linspace(0.06, 0.94, n)
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        xs = np.clip(np.round(p0[0] + t * (p1[0] - p0[0])).astype(int), 0, w - 1)
        ys = np.clip(np.round(p0[1] + t * (p1[1] - p0[1])).astype(int), 0, h - 1)
        out.append(float((edge_dil[ys, xs] > 0).mean()))
    return out


def _area_plausibility(q, shape):
    a = quad_area(q) / float(shape[0] * shape[1])
    if a < GEOM["area_lo"]:
        return a / GEOM["area_lo"]
    if a > 0.9:
        return max(0.0, (1.0 - a) / 0.1)
    return 1.0


def _stability(q, others, shape):
    """1 when another view proposes (almost) the same quadrilateral, 0 when none is close."""
    if not others:
        return 0.0
    diag = float(np.hypot(*shape[:2]))
    d = min(np.linalg.norm(q - o, axis=1).mean() / diag for o in others)
    return float(np.clip(1.0 - d / 0.03, 0.0, 1.0))


def score_candidate(q, edge_dil, others, shape, weights):
    sup = side_support(q, edge_dil)
    parts = dict(mean=float(np.mean(sup)), min=float(np.min(sup)),
                 area=_area_plausibility(q, shape), stab=_stability(q, others, shape))
    s = (weights["w_mean"] * parts["mean"] + weights["w_min"] * parts["min"] +
         weights["w_area"] * parts["area"] + weights["w_stab"] * parts["stab"])
    return s, parts


def refine_quad(q, gray):
    """Sub-pixel corner refinement around each detected corner."""
    pts = np.asarray(q, np.float32).reshape(-1, 1, 2).copy()
    try:
        cv2.cornerSubPix(gray, pts, (7, 7), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    except cv2.error:
        return q
    out = pts.reshape(4, 2)
    if np.linalg.norm(out - q, axis=1).max() > 8:   # a jump means it latched on to text
        return q
    return out


def pool_candidates(img, single_view=False):
    """All fused candidates with their score terms (used to tune the weights on dev data).

    Returns (scale, [(quad at detection scale, parts dict), ...]).
    """
    scale, views = detection_views(img)
    use_views = views[:1] if single_view else views
    per_view = [p1_candidates(v) + p2_candidates(v) for v in use_views]
    edge = np.zeros_like(views[0])
    for v in use_views:
        edge = cv2.bitwise_or(edge, edges_of(v))
    edge_dil = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    unit = dict(w_mean=1, w_min=1, w_area=1, w_stab=1)
    out = []
    for vi, cands in enumerate(per_view):
        others = [o for vj, cs in enumerate(per_view) if vj != vi for o in cs]
        for q in cands:
            _, parts = score_candidate(q, edge_dil, others, views[0].shape, unit)
            out.append((q, parts))
    return scale, out


def detect(img, method="fusion", weights=None, ablate=None):
    """Detect the page quadrilateral. Returns (quad in full-res coords or None, info).

    method: "P1" (contour, original view), "P2" (Hough, original view), "fusion" (ours).
    ablate: a score term to zero ("mean", "min", "area", "stab"), "views" (original gray view
    only) or "color" (the two gray views, without the chroma view).
    """
    weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
    scale, views = detection_views(img)
    gray = views[0]
    info = {"method": method}
    if method == "P1":
        c = p1_candidates(gray)
        quad = c[0] if c else None
    elif method == "P2":
        c = p2_candidates(gray)
        quad = c[0] if c else None
    elif method == "fusion":
        use_views = views[:1] if ablate == "views" else views[:N_GRAY_VIEWS] if ablate == "color" else views
        per_view = [p1_candidates(v) + p2_candidates(v) for v in use_views]
        edge = np.zeros_like(gray)
        for v in use_views:
            edge = cv2.bitwise_or(edge, edges_of(v))
        edge_dil = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        if ablate in ("mean", "min", "area", "stab"):
            weights["w_" + ablate] = 0.0
        best, best_s, best_parts = None, -1.0, None
        for vi, cands in enumerate(per_view):
            others = [o for vj, cs in enumerate(per_view) if vj != vi for o in cs]
            for q in cands:
                s, parts = score_candidate(q, edge_dil, others, gray.shape, weights)
                if s > best_s:
                    best, best_s, best_parts = q, s, parts
        info.update(score=best_s, parts=best_parts, n_candidates=sum(len(c) for c in per_view))
        total = sum(weights[k] for k in ("w_mean", "w_min", "w_area", "w_stab"))
        quad = best if (best is not None and best_s >= weights["tau"] * total) else None
    else:
        raise ValueError(method)
    if quad is None:
        return None, info
    quad = refine_quad(order_quad(quad), gray)
    return order_quad(quad / scale), info
