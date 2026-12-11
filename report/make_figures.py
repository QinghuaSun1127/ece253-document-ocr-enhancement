"""Charts of the final report, drawn from the result files (no number is typed in by hand).

    python report/make_figures.py [results_dir]

Writes vector PDFs to report/figures/ at their final print size (ICASSP column 3.39 in, page 7 in).
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

GRAY, BLUE, ORANGE = "#9c9c9c", "#257de0", "#f47230"   # no processing / baselines / ours
INK, INK2 = "#191919", "#555555"
COL, PAGE = 3.39, 7.0
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def hbars(ax, labels, values, colors, fmt="{:.1f}", xmax=None, pad=0.012):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.62)
    xmax = xmax or max(values) * 1.16
    for yi, v in zip(y, values):
        ax.text(v + pad * xmax, yi, fmt.format(v), va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
    ax.set_axisbelow(True)


# 1. page detection by background (SmartDoc 2015)
sd = json.load(open(R / "real_smartdoc_test.json", encoding="utf-8"))
meth = [("P1 contour", "P1 contour", BLUE), ("P2 Hough", "P2 Hough", BLUE), ("Fusion (ours)", "Fusion (ours)", ORANGE)]
fig, axes = plt.subplots(1, 5, figsize=(PAGE, 1.05), sharey=True)
for b, ax in enumerate(axes, 1):
    vals = [sd["mean_ji_by_background"][m][f"background0{b}"] for m, _, _ in meth]
    hbars(ax, [n for _, n, _ in meth], vals, [c for _, _, c in meth], fmt="{:.2f}", xmax=1.25, pad=0.02)
    ax.set_title(f"Background {b}", fontsize=8, loc="left", color=INK, pad=3)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xlabel("Mean Jaccard index", fontsize=7.5)
fig.subplots_adjust(wspace=0.12)
save(fig, "chart_perspective.pdf")

# 2. combined artifacts (SmartDoc-QA)
df = pd.read_csv(R / "real_sdqa_test.csv", keep_default_na=False)
allm = df.groupby("method").cer.mean()
rows = [("No processing", "No processing", GRAY), ("Fusion rectify", "Rectify only", BLUE),
        ("Shadow only (S1, no rectify)", "Shadow removal only", BLUE), ("P1 + S1", "P1 rectify + S1", BLUE),
        ("P2 + S1", "P2 rectify + S1", BLUE), ("Fusion + S1", "Fusion rectify + S1", ORANGE),
        ("Fusion + LIME+NLM > S1", "Fusion + low light + S1", ORANGE)]
fig, ax = plt.subplots(figsize=(COL, 1.75))
hbars(ax, [n for _, n, _ in rows], [allm[m] for m, _, _ in rows], [c for _, _, c in rows], xmax=39)
ax.set_xlabel("Mean CER (%), 400 held-out photos", fontsize=7.5)
save(fig, "chart_combined.pdf")

# 3. shadow step by lighting condition (SmartDoc-QA)
tab = df.pivot_table(index="method", columns="light", values="cer")
lights = ["L1", "L2", "L3", "L4", "L5"]
n = df[df.method == "No processing"].groupby("light").size()
fig, ax = plt.subplots(figsize=(COL, 1.6))
wbar = 0.36
for k, (m, lab, c) in enumerate((("Fusion rectify", "Rectified, no shadow stage", GRAY), ("Fusion + S1", "Rectified + S1", BLUE))):
    xs = [i + (k - 0.5) * (wbar + 0.03) for i in range(5)]
    ax.bar(xs, [tab.loc[m, l] for l in lights], width=wbar, color=c, label=lab)
    for x, l in zip(xs, lights):
        ax.text(x, tab.loc[m, l] + 1.2, f"{tab.loc[m, l]:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(5), [f"{l}\nn = {n[l]}" for l in lights])
ax.tick_params(axis="x", length=0, labelcolor=INK)
ax.set_ylim(0, 70)
ax.set_yticks([0, 20, 40, 60])
ax.set_ylabel("Mean CER (%)", fontsize=7.5)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
ax.set_axisbelow(True)
ax.tick_params(axis="y", labelcolor=INK2, labelsize=7.5)
ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2,
          borderaxespad=0.1, columnspacing=1.4)
save(fig, "chart_shadow_light.pdf")

# 4. low light: quality against cost (LOL)
lol = json.load(open(R / "real_lol_test.json", encoding="utf-8"))["all_heldout"]
pts = [("None", "No processing", GRAY, (6, -2), "left"), ("CLAHE", "CLAHE", BLUE, (6, -2), "left"),
       ("LIME", "LIME", BLUE, (6, -2), "left"), ("CLAHE + NLM", "CLAHE + NLM", BLUE, (6, -3), "left"),
       ("NLM before LIME", "NLM before LIME", BLUE, (-5, -8), "right"), ("LIME + NLM", "LIME + NLM", BLUE, (-6, -2), "right"),
       ("LIME + gain-aware (ours)", "Gain-aware NLM (ours)", ORANGE, (4, 7), "right")]
fig, ax = plt.subplots(figsize=(COL, 1.85))
for m, lab, c, off, ha in pts:
    ax.scatter(lol["time"][m], lol["ssim"][m], s=22, color=c, zorder=3, edgecolor="white", linewidth=0.6)
    ax.annotate(lab, (lol["time"][m], lol["ssim"][m]), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
ax.set_xscale("log")
ax.set_xlim(0.003, 2.0)
ax.set_ylim(0.58, 0.95)
ax.set_xticks([0.01, 0.1, 1.0], ["0.01", "0.1", "1"])
ax.set_xlabel("Runtime per image (s, log scale)", fontsize=7.5)
ax.set_ylabel("SSIM", fontsize=7.5)
ax.tick_params(axis="y", labelcolor=INK2, labelsize=7.5)
ax.grid(color="#e6e6e6", linewidth=0.5)
ax.set_axisbelow(True)
save(fig, "chart_lowlight.pdf")

# photographs: the example montages made by dococr/real_slides.py
for f in ("slide_dataset.jpg", "slide_shadow.jpg", "slide_perspective.jpg", "slide_lowlight.jpg", "slide_combined.jpg"):
    shutil.copyfile(R / "figures" / f, OUT / f.replace("slide_", "photo_"))
    print("copied", f)
