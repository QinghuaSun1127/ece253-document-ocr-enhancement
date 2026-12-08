"""Charts and example images sized for the final slides, from the real-photo experiments.

  python -m dococr.real_slides
"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import figures as F
from . import lowlight, perspective, shadow
from . import real as R
from .common import FIGS, RESULTS, imread, imwrite, to_gray01, to_u8
from .real_figures import BLUE, GREEN, ORANGE, fit, fit_to, label, row, stack

WHITE = (255, 255, 255)


def _json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def pad_to(img, w, h):
    """Fit inside w x h and centre on white."""
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    out = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def cover(img, w, h):
    """Fill w x h, cropping the centre."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    s = max(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (int(np.ceil(img.shape[1] * s)), int(np.ceil(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    y, x = (im.shape[0] - h) // 2, (im.shape[1] - w) // 2
    return im[y:y + h, x:x + w]


def hcat(tiles, gap=12):
    sep = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    out = []
    for t in tiles:
        out += [t, sep]
    return np.hstack(out[:-1])


def vcat(tiles, gap=12):
    sep = np.full((gap, tiles[0].shape[1], 3), 255, np.uint8)
    out = []
    for t in tiles:
        out += [t, sep]
    return np.vstack(out[:-1])


# ----------------------------------------------------------------------------- charts
def charts():
    plt.rcParams.update({"font.size": 17})
    sd = _json("real_smartdoc_test.json")
    names = ["P1 contour", "P2 Hough", "Fusion (ours)"]
    by = sd["mean_ji_by_background"]
    panels = {f"Background {i}": {n: by[n][f"background0{i}"] for n in names} for i in range(1, 6)}
    F.bar_panels(panels, names, "Mean Jaccard index", FIGS / "slide_chart_perspective.png", fmt="{:.2f}",
                 xmax=1.25, width=15.0)

    sq = _json("real_sdqa_test.json")["cer_by_light"]
    rows = [("No processing", "No processing", F.GRAY),
            ("Fusion rectify", "Rectify only", F.BLUE),
            ("Shadow only (S1, no rectify)", "Shadow removal only", F.BLUE),
            ("P1 + S1", "P1 rectify + S1", F.BLUE),
            ("P2 + S1", "P2 rectify + S1", F.BLUE),
            ("Fusion + S1", "Fusion rectify + S1", F.ORANGE),
            ("Fusion + LIME+NLM > S1", "Fusion + low light + S1", F.ORANGE)]
    vals = {lab: sq[k]["all"] for k, lab, _ in rows}
    cols = {lab: c for _, lab, c in rows}
    F.bar_panels({"CER %, 400 held-out real photos": vals}, list(vals), "", FIGS / "slide_chart_combined.png",
                 colors=cols, width=8.6)


# ----------------------------------------------------------------------------- example images
def slide_dataset(p):
    tiles = []
    it = [i for i in R.smartdoc_items() if i["bg"] == "background02" and i["doc"] == "datasheet004"][0]
    cap = cv2.VideoCapture(it["video"])
    for _ in range(40):
        ok, fr = cap.read()
    tiles.append(("SmartDoc: video frame", fr))
    tiles.append(("SmartDoc-QA: real shadow", imread(R.REAL / "sdqa" / "img" / "Sam_S_D4_L5_a0_b0.jpg")))
    name = [i for i in R.kligler_items() if i["split"] == "test"][0]["name"]
    tiles.append(("Kligler: real shadow", imread(R.REAL / "kligler" / "in" / name)))
    it = [i for i in R.lol_items() if i["src"] == "test"][3]
    tiles.append(("LOL: real low light", imread(it["low"])))
    it = [i for i in R.midv_items() if i["split"] == "test" and i["clip"] == "LG" and i["frame"] == 10][0]
    fr, gt, _, _ = R._midv_load(it)
    x0, y0, x1, y1 = gt[:, 0].min(), gt[:, 1].min(), gt[:, 0].max(), gt[:, 1].max()
    m = 420
    crop = fr[max(0, int(y0 - m)):int(y1 + m), :]
    tiles.append(("MIDV-2019: real low light", crop))
    out = hcat([label(cover(im, 560, 400), t, 1.0) for t, im in tiles], gap=14)
    imwrite(FIGS / "slide_dataset.jpg", out)


def slide_shadow(p):
    k = p["sdqa"]
    img = cv2.rotate(imread(R.REAL / "sdqa" / "img" / "Sam_S_D4_L5_a0_b0.jpg"), cv2.ROTATE_90_CLOCKWISE)
    quad, _ = perspective.detect(img, method="fusion", weights=R.sd_weights(p))
    rect = perspective.warp_to_a4(img, quad, R.SQ_OUT)
    s1, _ = shadow.remove_shadow(rect, method="S1", w=int(k["S1_w"]))
    sau, _ = shadow.remove_shadow(rect, method="sauvola", w=int(k["sauvola_w"]))
    crop = (slice(520, 980), slice(160, 1100))
    left = label(cover(img, 600, 800), "Phone photo", 1.3)
    right = vcat([label(cover(rect[crop], 940, 394), "Rectified (real shadow)", 1.1),
                  label(cover(to_u8(s1)[crop], 940, 394), "S1 closing", 1.1)])
    imwrite(FIGS / "slide_shadow.jpg", hcat([left, right]))


def _draw(fr, gt, quads, thick=8):
    vis = fr.copy()
    cv2.polylines(vis, [np.int32(gt)], True, GREEN, thick + 6)
    for q, col in quads:
        if q is not None:
            cv2.polylines(vis, [np.int32(q)], True, col, thick)
    return vis


def slide_perspective(p):
    df = pd.read_csv(RESULTS / "real_smartdoc_test.csv")
    piv = df.pivot_table(index=["bg", "doc", "frame"], columns="method", values="ji")
    picks = []
    a = piv[(piv.index.get_level_values("bg") == "background02") & (piv["Fusion (ours)"] > 0.95)
            & (piv["P2 Hough"] < 0.5)]
    picks.append(("Desk 2", a.index[len(a) // 2] if len(a) else None))
    a = piv[(piv.index.get_level_values("bg") == "background04") & (piv["Fusion (ours)"] > 0.95)
            & (piv["P1 contour"] < 0.5)]
    picks.append(("Desk 4", a.index[len(a) // 2] if len(a) else None))
    a = piv[(piv.index.get_level_values("bg") == "background05")]
    picks.append(("Desk 5: all fail", a.index[len(a) // 2]))
    perspective.set_geometry(**perspective.GEOM_SMALL_PAGE)
    tiles = []
    items = {(i["bg"], i["doc"]): i for i in R.smartdoc_items()}
    for title, key in picks:
        if key is None:
            continue
        bg, doc, frame = key
        it = items[(bg, doc)]
        gt = R._sd_gt(it["gt"])
        cap = cv2.VideoCapture(it["video"])
        for _ in range(int(frame)):
            ok, fr = cap.read()
        quads = [(perspective.detect(fr, method=m, weights=R.sd_weights(p))[0], c)
                 for m, c in (("P1", BLUE), ("P2", (200, 60, 160)), ("fusion", ORANGE))]
        tiles.append(label(cover(_draw(fr, gt[int(frame)], quads), 700, 394), title, 1.0))
    it = [i for i in R.midv_items() if i["split"] == "test" and i["clip"] == "LG" and i["frame"] == 10][0]
    fr, gt, _, _ = R._midv_load(it)
    quads = [(perspective.detect(fr, method=m, weights=R.sd_weights(p))[0], c)
             for m, c in (("P1", BLUE), ("P2", (200, 60, 160)), ("fusion", ORANGE))]
    vis = _draw(fr, gt, quads, 10)
    y0, y1 = int(max(0, gt[:, 1].min() - 500)), int(gt[:, 1].max() + 500)
    bright = np.clip(vis[y0:y1].astype(np.float32) * 2.2, 0, 255).astype(np.uint8)
    tiles.append(label(cover(bright, 700, 394), "MIDV low light (shown x2.2)", 1.0))
    perspective.set_geometry(min_area=0.12, max_area=0.98, min_side=0.15, area_lo=0.2, min_line=0.12)
    legend = np.full((64, 1412, 3), 255, np.uint8)
    for i, (t, c) in enumerate((("ground truth", GREEN), ("P1", BLUE), ("P2", (200, 60, 160)), ("fusion (ours)", ORANGE))):
        cv2.line(legend, (20 + i * 350, 32), (80 + i * 350, 32), c, 8)
        cv2.putText(legend, t, (95 + i * 350, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
    imwrite(FIGS / "slide_perspective.jpg", vcat([hcat(tiles[:2]), hcat(tiles[2:]), legend]))


def slide_lowlight(p):
    L, M = p["lol"], p["midv"]
    it = [i for i in R.lol_items() if i["src"] == "test"][3]
    img, ref = imread(it["low"]), imread(it["high"])
    r01 = to_gray01(ref)
    ga = dict(method="lime", gamma=L["gamma"])
    crop = (slice(120, 320), slice(180, 480))
    outs = [("Real low-light photo", to_u8(to_gray01(img))),
            ("LIME", fit_to(lowlight.enhance(img, **ga)[0], r01)),
            ("LIME + NLM", fit_to(lowlight.enhance(img, **dict(ga, denoise="nlm", k_uniform=L["k_lime"]))[0], r01)),
            ("Normal-light photo", to_u8(r01))]
    top = hcat([label(cv2.resize(o[crop], (462, 308), interpolation=cv2.INTER_CUBIC), t, 0.9) for t, o in outs])
    it = [i for i in R.midv_items() if i["split"] == "test" and i["clip"] == "LG" and i["frame"] == 10][0]
    fr, gt, fields, (tw, th) = R._midv_load(it)
    rect = R._warp_ordered(fr, gt, (R.MIDV_W, int(round(R.MIDV_W * th / tw))))
    ga = dict(method="lime", gamma=M["gamma"])
    c2 = (slice(330, 830), slice(480, 1230))
    a = to_u8(to_gray01(rect))[c2]
    b = to_u8(lowlight.enhance(rect, **dict(ga, denoise="nlm", k_uniform=M["k_lime"]))[0])[c2]
    y0 = int(max(0, gt[:, 1].min() - 600))
    frame = cover(fr[y0:int(gt[:, 1].max() + 600)], 462, 308)
    bot = hcat([label(frame, "MIDV-2019 frame, median gray 8/255", 0.75),
                label(cover(a, 699, 308), "Rectified card", 0.9), label(cover(b, 699, 308), "LIME + NLM", 0.9)])
    imwrite(FIGS / "slide_lowlight.jpg", vcat([top, bot]))


def slide_combined(p):
    k = p["sdqa"]
    img = cv2.rotate(imread(R.REAL / "sdqa" / "img" / "Nok_M_D2_L4_a-10_b5.jpg"), cv2.ROTATE_90_CLOCKWISE)
    quad, _ = perspective.detect(img, method="fusion", weights=R.sd_weights(p))
    rect = perspective.warp_to_a4(img, quad, R.SQ_OUT)
    s1, _ = shadow.remove_shadow(rect, method="S1", w=int(k["S1_w"]))
    vis = img.copy()
    cv2.polylines(vis, [quad.astype(np.int32)], True, ORANGE, 16)
    tiles = [label(cover(vis, 480, 660), "Real photo: tilt + shadow", 0.95),
             label(cover(rect, 480, 660), "Rectified", 0.95),
             label(cover(to_u8(s1), 480, 660), "Rectified + S1", 0.95)]
    imwrite(FIGS / "slide_combined.jpg", hcat(tiles))


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    params = R.load_params()
    charts()
    slide_dataset(params)
    slide_shadow(params)
    slide_perspective(params)
    slide_lowlight(params)
    slide_combined(params)
    print("slide figures written")
