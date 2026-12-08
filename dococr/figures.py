"""Charts and qualitative examples for the slides.  Usage: python -m dococr.figures"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import perspective
from .common import DATA, FIGS, RESULTS, imread, imwrite, load_manifest, to_u8
from .experiments import combined_specs, lowlight_specs, persp_weights, shadow_specs
from .pipeline import apply_steps, rectify

GRAY, BLUE, ORANGE = "#9c9c9c", "#257de0", "#f47230"   # no processing / baselines / ours
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 13, "axes.edgecolor": "#cfcfcf",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})


def color_of(name):
    if "ours" in name.lower() or name.lower().startswith("fusion") or name.startswith("Auto: rect>LL>shadow") \
            and "," not in name and "(" not in name:
        return ORANGE
    if name.lower() in ("no correction", "none", "no processing", "no rectification"):
        return GRAY
    return BLUE


def bar_panels(panels, order, xlabel, path, fmt="{:.1f}", xmax=None, colors=None, width=13.0):
    """Small multiples of horizontal bars sharing one x scale. panels: {title: {method: value}}."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(width, 0.48 * len(order) + 1.5), sharey=True)
    axes = np.atleast_1d(axes)
    top = xmax or max(v for p in panels.values() for v in p.values() if v == v) * 1.18 + 1e-9
    for ax, (title, vals) in zip(axes, panels.items()):
        ys = np.arange(len(order))[::-1]
        xs = [vals.get(m, np.nan) for m in order]
        cols = [(colors or {}).get(m, color_of(m)) for m in order]
        ax.barh(ys, xs, height=0.62, color=cols)
        for y, x in zip(ys, xs):
            if x == x:
                ax.text(x + top * 0.015, y, fmt.format(x), va="center", ha="left", color=INK, fontsize=12)
        ax.set_yticks(ys)
        ax.set_yticklabels(order)
        ax.set_xlim(0, top)
        ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ebebeb", linewidth=1)
        ax.set_axisbelow(True)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def charts(res):
    sc = res["shadow_cer"]
    order = ["No correction", "Sauvola", "S2 percentile", "S2 + text-scale (ours)", "S1 closing",
             "S1 + text-scale (ours)"]
    bar_panels({"No shadow": sc["none"], "Soft shadow": sc["soft"], "Hard shadow": sc["hard"]}, order,
               "CER % (12 test pages x 3 angles)", FIGS / "chart_shadow.png", fmt="{:.2f}")

    ps = res["persp_success"]
    names = {"P1": "P1 contour", "P2": "P2 Hough", "fusion": "Fusion (ours)"}
    groups = ["well-lit, no shadow", "soft shadow", "hard shadow", "low light (front)",
              "combined (25 deg + hard + ~20 lux)"]
    titles = ["Well-lit", "Soft shadow", "Hard shadow", "Low light", "Combined"]
    panels = {t: {names[k]: ps[g][k] for k in names} for t, g in zip(titles, groups)}
    bar_panels(panels, list(names.values()), "Detection success %", FIGS / "chart_perspective.png",
               fmt="{:.0f}", xmax=118)

    lc = res["lowlight_cer"]
    order = ["None", "CLAHE", "LIME", "CLAHE + NLM", "NLM before LIME", "LIME + NLM", "LIME + gain-aware (ours)"]
    bar_panels({"Well-lit (bypass check)": lc["a00_none"], "~20 lux": lc["a00_lux20"], "~5 lux": lc["a00_lux05"]},
               order, "CER % (12 test pages)", FIGS / "chart_lowlight.png")

    cc = res["combined_cer"]
    order = ["No processing", "Auto: rect only", "Auto: rect>shadow>LL", "P1: rect>LL>shadow",
             "P2: rect>LL>shadow", "Auto: rect>LL>shadow", "Auto: rect>LL>shadow, baselines"]
    labels = {"No processing": "No processing", "Auto: rect only": "Fusion rectify only",
              "P1: rect>LL>shadow": "P1 > low light > shadow", "P2: rect>LL>shadow": "P2 > low light > shadow",
              "Auto: rect>shadow>LL": "Fusion > shadow > low light",
              "Auto: rect>LL>shadow": "Fusion > low light > shadow, adapted modules",
              "Auto: rect>LL>shadow, baselines": "Fusion > LIME+NLM > S1 closing (best)"}
    vals = {labels[k]: cc[k] for k in order}
    cols = {labels[k]: BLUE for k in order}
    cols["No processing"] = GRAY
    cols[labels["Auto: rect>LL>shadow, baselines"]] = ORANGE
    bar_panels({"25 deg + hard shadow + ~20 lux": vals}, list(vals), "CER % (12 test pages)",
               FIGS / "chart_combined.png", colors=cols, width=9.5)

    ab = {k.replace("Auto: ", ""): v for k, v in cc.items() if k.startswith("Auto: rect>LL")}
    ren = {"rect>LL>shadow": "Full pipeline (ours)", "rect>LL (no shadow step)": "without shadow step",
           "rect>LL>shadow, baselines": "baseline modules (no adaptations)",
           "rect>LL>shadow, no denoise": "without denoising"}
    vals = {ren[k]: ab[k] for k in ren if k in ab}
    vals["without low-light step"] = cc["Auto: rect>shadow (no low-light step)"]
    vals["without rectification"] = cc["No processing"]
    cols = {k: BLUE for k in vals}
    cols["Full pipeline (ours)"] = ORANGE
    bar_panels({"Ablation on combined photos": vals}, list(vals), "CER % (12 test pages)",
               FIGS / "chart_ablation.png", colors=cols, width=9.5)


def _label(img, text):
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    bar = np.full((54, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (10, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def _row(tiles, pad=14):
    h = max(t.shape[0] for t in tiles)
    out = []
    for t in tiles:
        if t.shape[0] < h:
            t = np.vstack([t, np.full((h - t.shape[0], t.shape[1], 3), 255, np.uint8)])
        out += [t, np.full((h, pad, 3), 255, np.uint8)]
    return np.hstack(out[:-1])


def examples(p):
    root = str(DATA / "sim" / "test")
    man = {e["file"]: e for e in load_manifest(root)}
    crop = lambda im: im[430:1010, 60:1180]

    # shadow: hard shadow, front view
    e = man["p14_a00_hard.jpg"]
    rect, _ = rectify(imread(f"{root}/{e['file']}"), "gt", e["corners"])
    specs = {s["name"]: s for s in shadow_specs(p)}
    tiles = [_label(crop(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)), "Input (hard shadow)")]
    for n in ("Sauvola", "S2 percentile", "S1 + text-scale (ours)"):
        tiles.append(_label(crop(to_u8(apply_steps(rect, specs[n]["steps"]))), n))
    imwrite(FIGS / "example_shadow.jpg", np.vstack([_row(tiles[:2]), np.full((14, 2254, 3), 255, np.uint8),
                                                    _row(tiles[2:])]))

    # low light: ~5 lux
    e = man["p14_a00_lux05.jpg"]
    rect, _ = rectify(imread(f"{root}/{e['file']}"), "gt", e["corners"])
    specs = {s["name"]: s for s in lowlight_specs(p)}
    c2 = lambda im: im[470:800, 80:900]
    tiles = [_label(c2(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)), "Input (~5 lux)")]
    for n in ("LIME", "LIME + NLM", "LIME + gain-aware (ours)"):
        tiles.append(_label(c2(to_u8(apply_steps(rect, specs[n]["steps"]))), n))
    imwrite(FIGS / "example_lowlight.jpg", np.vstack([_row(tiles[:2]), np.full((14, 1654, 3), 255, np.uint8),
                                                      _row(tiles[2:])]))

    # perspective: detections drawn on a hard-shadow photo
    e = man["p13_a45_hard.jpg"]
    img = imread(f"{root}/{e['file']}")
    tiles = []
    for m, name in (("P1", "P1 contour"), ("P2", "P2 Hough"), ("fusion", "Fusion (ours)")):
        q, _ = perspective.detect(img, method=m, weights=persp_weights(p))
        vis = img.copy()
        if q is not None:
            cv2.polylines(vis, [q.astype(np.int32)], True, (48, 114, 244), 12, cv2.LINE_AA)
        tiles.append(_label(cv2.resize(vis, (600, 800)), name + ("" if q is not None else ": no page found")))
    q, _ = perspective.detect(img, method="fusion", weights=persp_weights(p))
    if q is not None:
        tiles.append(_label(cv2.resize(perspective.warp_to_a4(img, q), (566, 800)), "Rectified to A4"))
    imwrite(FIGS / "example_perspective.jpg", _row(tiles))

    # combined: photo -> rectified -> full pipeline
    e = man["p14_a25_hard_lux20.jpg"]
    img = imread(f"{root}/{e['file']}")
    specs = {s["name"]: s for s in combined_specs(p)}
    full = specs["Auto: rect>LL>shadow"]
    rect, _ = rectify(img, "fusion", e["corners"], full["weights"])
    out = to_u8(apply_steps(rect, full["steps"]))
    tiles = [_label(cv2.resize(img, (600, 800)), "Input: 25 deg + hard shadow + ~20 lux"),
             _label(cv2.resize(rect, (566, 800)), "After rectification"),
             _label(cv2.resize(out, (566, 800)), "After low light > shadow")]
    imwrite(FIGS / "example_combined.jpg", _row(tiles))
    imwrite(FIGS / "example_combined_zoom.jpg",
            _row([_label(crop(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)), "Rectified input"),
                  _label(crop(out), "Full pipeline output")]))

    # dataset overview: the 12 conditions of one page
    names = [f"p14_{c}.jpg" for c in ("a00_none", "a00_soft", "a00_hard", "a25_none", "a25_soft", "a25_hard",
                                      "a45_none", "a45_soft", "a45_hard", "a00_lux20", "a00_lux05",
                                      "a25_hard_lux20")]
    th = [cv2.resize(imread(f"{root}/{n}"), (300, 400)) for n in names]
    imwrite(FIGS / "example_dataset.jpg", np.vstack([_row(th[:6], 8), np.full((8, 1840, 3), 255, np.uint8),
                                                     _row(th[6:], 8)]))


if __name__ == "__main__":
    res = json.loads((RESULTS / "test_results.json").read_text(encoding="utf-8"))
    charts(res)
    examples(res["params"])
    print("figures written to", FIGS)
