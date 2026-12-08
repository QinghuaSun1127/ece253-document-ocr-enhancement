"""Example montages from the real-photo experiments (run after dococr.real has finished).

  python -m dococr.real_figures
"""
import cv2
import numpy as np

from . import lowlight, perspective, shadow
from . import real as R
from .common import FIGS, imread, imwrite, to_gray01, to_u8

BLUE, ORANGE, GREEN = (224, 125, 37), (48, 114, 244), (60, 180, 60)      # BGR


def label(img, text, scale=0.9):
    img = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (0, 0), (tw + 16, th + 18), (255, 255, 255), -1)
    cv2.putText(img, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 2, cv2.LINE_AA)
    return img


def fit(img, h):
    s = h / img.shape[0]
    return cv2.resize(img, (int(round(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def row(tiles, h, gap=10):
    tiles = [fit(t if t.ndim == 3 else cv2.cvtColor(t, cv2.COLOR_GRAY2BGR), h) for t in tiles]
    sep = np.full((h, gap, 3), 255, np.uint8)
    out = []
    for t in tiles:
        out += [t, sep]
    return np.hstack(out[:-1])


def stack(rows, gap=10):
    w = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        pad = np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)
        out += [np.hstack([r, pad]), np.full((gap, w, 3), 255, np.uint8)]
    return np.vstack(out[:-1])


def fig_shadow(p):
    k = p["sdqa"]
    rows = []
    for fn in ("Sam_S_D4_L5_a0_b0.jpg", "Nok_M_D2_L4_a-10_b5.jpg"):
        img = cv2.rotate(imread(R.REAL / "sdqa" / "img" / fn), cv2.ROTATE_90_CLOCKWISE)
        quad, _ = perspective.detect(img, method="fusion", weights=R.sd_weights(p))
        rect = img if quad is None else perspective.warp_to_a4(img, quad, R.SQ_OUT)
        s1, _ = shadow.remove_shadow(rect, method="S1", w=int(k["S1_w"]))
        s2, _ = shadow.remove_shadow(rect, method="S2", w=int(k["S2_w"]))
        sau, _ = shadow.remove_shadow(rect, method="sauvola", w=int(k["sauvola_w"]))
        vis = img.copy()
        if quad is not None:
            cv2.polylines(vis, [quad.astype(np.int32)], True, ORANGE[::-1][::-1], 14)
        crop = (slice(500, 1300), slice(150, 1500))
        rows.append(row([label(vis, "Phone photo (SmartDoc-QA)", 2.2), label(rect, "Rectified", 1.4),
                         label(to_u8(s1), "S1 closing", 1.4)], 620))
        rows.append(row([label(rect[crop], "Rectified, real shadow"), label(to_u8(sau)[crop], "Sauvola"),
                         label(to_u8(s1)[crop], "S1 closing"), label(to_u8(s2)[crop], "S2 percentile")], 300))
    kk = p["kligler"]
    name = [i for i in R.kligler_items() if i["split"] == "test"][0]["name"]
    a = R.resize_max(imread(R.REAL / "kligler" / "in" / name), 1600)
    b = R.resize_max(imread(R.REAL / "kligler" / "gt" / name), 1600)
    s1, _ = shadow.remove_shadow(a, method="S1", w=int(kk["S1_w"]))
    rows.append(row([label(a, "Kligler: real shadow", 1.2), label(to_u8(s1), "S1 closing", 1.2),
                     label(b, "Shadow-free photo", 1.2)], 420))
    imwrite(FIGS / "real_example_shadow.jpg", stack(rows))


def fig_perspective(p):
    perspective.set_geometry(**perspective.GEOM_SMALL_PAGE)
    tiles = []
    for bg in ("background01", "background02", "background03", "background04", "background05"):
        it = [i for i in R.smartdoc_items() if i["bg"] == bg and i["doc"] == "letter004"][0]
        gt = R._sd_gt(it["gt"])
        cap = cv2.VideoCapture(it["video"])
        k = 0
        while True:
            ok, fr = cap.read()
            k += 1
            if not ok or (k == 49 and k in gt):
                break
        if not ok:
            continue
        vis = fr.copy()
        cv2.polylines(vis, [gt[k].astype(np.int32)], True, GREEN, 10)
        for method, col in (("P1", BLUE), ("fusion", ORANGE)):
            q, _ = perspective.detect(fr, method=method, weights=R.sd_weights(p))
            if q is not None:
                cv2.polylines(vis, [q.astype(np.int32)], True, col, 5)
        tiles.append(label(vis, bg, 1.6))
    perspective.set_geometry(min_area=0.12, max_area=0.98, min_side=0.15, area_lo=0.2, min_line=0.12)
    legend = np.full((70, 1400, 3), 255, np.uint8)
    for i, (t, c) in enumerate((("ground truth", GREEN), ("P1 contour", BLUE), ("fusion (ours)", ORANGE))):
        cv2.line(legend, (20 + i * 440, 35), (90 + i * 440, 35), c, 8)
        cv2.putText(legend, t, (105 + i * 440, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
    imwrite(FIGS / "real_example_perspective.jpg", stack([row(tiles[:3], 330), row(tiles[3:], 330), legend]))


def fit_to(out01, ref01):
    """The global affine intensity fit used by the PSNR / SSIM metric, applied for display."""
    a = np.vstack([out01.ravel(), np.ones(out01.size)]).T
    coef, *_ = np.linalg.lstsq(a, ref01.ravel(), rcond=None)
    return to_u8(np.clip(coef[0] * out01 + coef[1], 0, 1))


def fig_lowlight(p):
    L = p["lol"]
    rows = []
    it = [i for i in R.lol_items() if i["src"] == "test"][3]
    img, ref = imread(it["low"]), imread(it["high"])
    r01 = to_gray01(ref)
    ga = dict(method="lime", gamma=L["gamma"])
    crop = (slice(120, 320), slice(180, 480))
    outs = [("LOL: real low light", img),
            ("LIME", fit_to(lowlight.enhance(img, **ga)[0], r01)),
            ("LIME + NLM", fit_to(lowlight.enhance(img, **dict(ga, denoise="nlm", k_uniform=L["k_lime"]))[0], r01)),
            ("LIME + gain-aware", fit_to(lowlight.enhance(img, **dict(ga, denoise="gain", k_weak=L["k_weak"],
                                                                      k_strong=L["k_strong"], g0=L["g0"]))[0], r01)),
            ("Normal-light photo", to_u8(r01))]
    rows.append(row([label(o, t) for t, o in outs], 300))
    rows.append(row([label(cv2.resize(o[crop], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), t + " (crop)")
                     for t, o in outs[1:]], 300))
    if "midv" in p:
        M = p["midv"]
        it = [i for i in R.midv_items() if i["split"] == "test" and i["clip"] == "LG" and i["frame"] == 10][0]
        fr, gt, fields, (tw, th) = R._midv_load(it)
        rect = R._warp_ordered(fr, gt, (R.MIDV_W, int(round(R.MIDV_W * th / tw))))
        ga = dict(method="lime", gamma=M["gamma"])
        vis = fr.copy()
        cv2.polylines(vis, [gt.astype(np.int32)], True, GREEN, 12)
        rows.append(row([label(vis, "MIDV-2019: real low light", 2.4), label(to_u8(to_gray01(rect)), "Rectified"),
                         label(to_u8(lowlight.enhance(rect, **ga)[0]), "LIME"),
                         label(to_u8(lowlight.enhance(rect, **dict(ga, denoise="nlm", k_uniform=M["k_lime"]))[0]),
                               "LIME + NLM")], 330))
    imwrite(FIGS / "real_example_lowlight.jpg", stack(rows))


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    params = R.load_params()
    fig_shadow(params)
    fig_perspective(params)
    fig_lowlight(params)
    print("figures written to", FIGS)
