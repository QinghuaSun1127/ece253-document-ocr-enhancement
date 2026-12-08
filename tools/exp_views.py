"""Experiment on SmartDoc DEVELOPMENT videos only: which extra detection views give the fusion
pool a correct candidate on the cluttered desk (background05)?"""
import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # repository root, for "import dococr"

from dococr import perspective as P, real as R

BASE = P.detection_views


def extra(small, gray, kind):
    if kind == "sat":                       # HSV saturation: white paper vs tinted desk
        return cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1], (5, 5), 0)
    if kind.startswith("hi"):               # highlight view: clamp everything darker than a percentile
        t = float(np.percentile(gray, float(kind[2:] or 50)))
        v = np.clip((gray.astype(np.float32) - t) / max(255.0 - t, 1.0), 0, 1)
        return (v * 255).astype(np.uint8)
    if kind.startswith("wh"):               # whiteness view: min(R,G,B) clamped below a percentile
        m = cv2.GaussianBlur(small.min(axis=2), (3, 3), 0)
        t = float(np.percentile(m, float(kind[2:] or 50)))
        v = np.clip((m.astype(np.float32) - t) / max(float(m.max()) - t, 1.0), 0, 1)
        return (v * 255).astype(np.uint8)
    if kind.startswith("chr"):              # chroma max(R,G,B) - min(R,G,B): saturation without the 1/V noise gain
        c = small.max(axis=2).astype(np.int16) - small.min(axis=2).astype(np.int16)
        g = float(kind[3:] or 1)
        return cv2.GaussianBlur(np.clip(c * g, 0, 255).astype(np.uint8), (5, 5), 0)
    if kind == "none":
        return gray
    if kind == "bgd":                       # Lab distance to the dominant border colour
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        b = max(4, int(0.04 * max(small.shape[:2])))
        border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                                 lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
        d = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
        return np.clip(d * 3, 0, 255).astype(np.uint8)
    raise ValueError(kind)


def make_views(kinds):
    def views(img):
        scale, vs = BASE(img)
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return scale, vs + [extra(small, vs[0], k) for k in kinds]
    return views


def contrast(q, white, delta=30.0, n=40):
    """|mean over sides| of the signed whiteness step across each side (inside minus outside)."""
    h, w = white.shape
    d = 0.015 * float(np.hypot(h, w))
    c = q.mean(axis=0)
    t = np.linspace(0.1, 0.9, n)[:, None]
    out = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        pts = p0 + t * (p1 - p0)
        nrm = np.array([-(p1 - p0)[1], (p1 - p0)[0]], np.float32)
        nrm /= (np.linalg.norm(nrm) + 1e-9)
        if np.dot(c - (p0 + p1) / 2, nrm) < 0:
            nrm = -nrm
        vals = []
        for sgn in (1, -1):
            xy = pts + sgn * d * nrm
            xs = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
            ys = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
            vals.append(float(np.median(white[ys, xs])))
        out.append(np.clip((vals[0] - vals[1]) / delta, -1, 1))
    return float(abs(np.mean(out)))


def worker(task):
    item, step, kinds = task
    P.set_geometry(**P.GEOM_SMALL_PAGE)
    P.EDGE.update(R.load_params().get("edge", {}))
    P.detection_views = make_views(kinds)
    gt = R._sd_gt(item["gt"])
    cap = cv2.VideoCapture(item["video"])
    rows, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step or i not in gt:
            continue
        scale, cands = P.pool_candidates(fr)
        small = cv2.resize(fr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        white = cv2.GaussianBlur(small.min(axis=2), (5, 5), 0).astype(np.float32)
        rows.append(dict(bg=item["bg"], doc=item["doc"], frame=i,
                         cands=[dict(parts, con=contrast(q, white), ji=R.sd_jaccard(q / scale, gt[i]))
                                for q, parts in cands]))
    cap.release()
    return rows


def tune(frames):
    n = len(frames)
    arrs = [(np.array([[c["mean"], c["min"], c["area"], c["stab"], c["con"]] for c in f["cands"]],
                      np.float32).reshape(-1, 5),
             np.array([c["ji"] for c in f["cands"]], np.float32)) for f in frames]
    grid = [0.0, 0.1, 0.2, 0.35, 0.5]
    best, best_val, best_sel = None, -1e9, None
    for wm, wn, wa, ws, wc in itertools.product(grid, grid, [0.0, 0.1, 0.2, 0.35], [0.0, 0.1, 0.2], CON_GRID):
        tot = wm + wn + wa + ws + wc
        if tot <= 0:
            continue
        wv = np.float32([wm, wn, wa, ws, wc]) / tot
        top = [(float((p @ wv).max()), float(j[int((p @ wv).argmax())])) if len(j) else (-1.0, 0.0) for p, j in arrs]
        sc, ji = np.array(top).T
        for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            acc = sc >= tau
            val = float((ji * acc).sum() / n) - 0.5 * float((acc & (ji < 0.5)).sum() / n)
            if val > best_val:
                best_val, best, best_sel = val, (wv.round(3).tolist(), tau), ji * acc
    return best, best_sel


if __name__ == "__main__":
    variants = [v.split("+") if v else [] for v in sys.argv[1:]] or [[]]
    items = [i for i in R.smartdoc_items() if i["split"] == "dev"]
    with Pool(20) as pool:
        for kinds in variants:
            res = pool.map(worker, [(i, 12, kinds) for i in items], chunksize=1)
            frames = [r for rows in res for r in rows]
            df = pd.DataFrame(dict(bg=[f["bg"][-2:] for f in frames],
                                   oracle=[max((c["ji"] for c in f["cands"]), default=0.0) for f in frames],
                                   n=[len(f["cands"]) for f in frames]))
            for CON_GRID in ([0.0], [0.0, 0.1, 0.2, 0.35, 0.5, 0.7]):
                best, sel = tune(frames)
                print("  contrast grid", CON_GRID[-1], "tuned JI %.3f" % sel.mean(), best,
                      pd.Series(sel).groupby(df.bg).mean().round(3).tolist(), flush=True)
            df["sel"] = sel
            df["wrong"] = (sel < 0.5) & (sel > 0)
            print("views +", kinds, "| frames", len(df), "| cands/frame %.1f" % df.n.mean(),
                  "| oracle %.3f" % df.oracle.mean(), "| tuned JI %.3f" % df.sel.mean(), "| weights", best, flush=True)
            print(df.groupby("bg").agg(oracle=("oracle", "mean"), tuned=("sel", "mean")).round(3).T.to_string(), flush=True)
