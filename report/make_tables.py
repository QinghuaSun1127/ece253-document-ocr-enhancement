"""Bodies of the result tables of the final report, written from the result files.

    python report/make_tables.py [results_dir]

Each file in report/tables/ holds the rows of one tabular; report.tex supplies the header.
"""
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)


def load(name):
    return json.load(open(R / name, encoding="utf-8"))


def write(name, rows):
    (OUT / name).write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("wrote", name, f"({len(rows)} rows)")


def row(*cells):
    return " & ".join(cells) + r" \\"


OURS = r"\,$\star$"


def r3(x):
    """Three decimals, half up, from the 4-decimal value kept in the JSON (0.9075 is 0.908, as on the slides)."""
    return str(Decimal(str(x)).quantize(Decimal("0.001"), ROUND_HALF_UP))

# ---------------------------------------------------------------- shadow, Kligler
k = load("real_kligler_test.json")["table"]
rows = []
for m, lab in (("No correction", "No processing"), ("Sauvola", "Sauvola binarization"), ("S1 closing", "S1 closing"),
               ("S1 + text-scale (ours)", "S1 text-scale" + OURS), ("S2 percentile", "S2 percentile"),
               ("S2 + text-scale (ours)", "S2 text-scale" + OURS)):
    ssim, psnr = k["ssim"][m], k["psnr"][m]
    rows.append(row(lab, "--" if ssim != ssim else f"{ssim:.3f}", "--" if psnr != psnr else f"{psnr:.2f}",
                    f"{k['cer'][m]:.1f}", f"{k['time'][m]:.2f}"))
write("kligler.tex", rows)

# ---------------------------------------------------------------- SmartDoc-QA
df = pd.read_csv(R / "real_sdqa_test.csv", keep_default_na=False)
by_light = df.pivot_table(index="method", columns="light", values="cer")
df["grp"] = df.light.map(lambda x: "even" if x in ("L1", "L2") else "shadow")
by_grp = df.pivot_table(index="method", columns="grp", values="cer")
mean, med, tim = df.groupby("method").cer.mean(), df.groupby("method").cer.median(), df.groupby("method").time.mean()

rows = []
for m, lab in (("Fusion rectify", "None"), ("Fusion + Sauvola", "Sauvola"), ("Fusion + S1", "S1"),
               ("Fusion + S1 text-scale (ours)", "S1 text-scale" + OURS), ("Fusion + S2", "S2"),
               ("Fusion + S2 text-scale (ours)", "S2 text-scale" + OURS)):
    rows.append(row(lab, *[f"{by_light.loc[m, l]:.1f}" for l in ("L1", "L2", "L3", "L4", "L5")],
                    f"{mean[m]:.1f}", f"{med[m]:.1f}", f"{tim[m]:.2f}"))
write("sdqa_shadow.tex", rows)

rows = []
groups = ((("No processing", "No processing"), ("Fusion rectify", "Rectify only (fusion)"),
           ("Shadow only (S1, no rectify)", "S1 only, no rectification")),
          (("P1 + S1", "P1 rectify + S1"), ("P2 + S1", "P2 rectify + S1"), ("Fusion + S1", "Fusion rectify" + OURS + " + S1")),
          (("Fusion + LIME+NLM", "Fusion + LIME+NLM"), ("Fusion + LIME+NLM > S1", r"Fusion + LIME+NLM $\rightarrow$ S1"),
           ("Fusion + S1 > LIME+NLM", r"Fusion + S1 $\rightarrow$ LIME+NLM"),
           ("Fusion + gain-aware > S1 text-scale (all ours)", "Fusion + all three adaptations" + OURS)))
for gi, g in enumerate(groups):
    if gi:
        rows.append(r"\midrule")
    for m, lab in g:
        rows.append(row(lab, f"{by_grp.loc[m, 'even']:.1f}", f"{by_grp.loc[m, 'shadow']:.1f}", f"{mean[m]:.1f}",
                        f"{med[m]:.1f}", f"{tim[m]:.2f}"))
write("sdqa_combined.tex", rows)

# ---------------------------------------------------------------- perspective, SmartDoc 2015
sd = load("real_smartdoc_test.json")["overall"]
rows = []
groups = ((("P1 contour", "P1 contour"), ("P2 Hough", "P2 Hough"), ("Fusion (ours)", "Fusion" + OURS)),
          (("Fusion - chroma view", r"\quad without chroma view"), ("Fusion - second view", r"\quad gray view only"),
           ("Fusion - mean term", r"\quad without mean term"), ("Fusion - min term", r"\quad without min term"),
           ("Fusion - area term", r"\quad without area term")))
for gi, g in enumerate(groups):
    if gi:
        rows.append(r"\midrule")
    for m, lab in g:
        o = sd[m]
        rows.append(row(lab, f"{o['ji']:.3f}", f"{100 * o['ji90']:.1f}", f"{100 * o['wrong']:.1f}", f"{100 * o['none']:.1f}",
                        f"{o['time']:.2f}"))
write("smartdoc.tex", rows)

# ---------------------------------------------------------------- low light, LOL and MIDV-2019
lol = load("real_lol_test.json")["all_heldout"]
mv = load("real_midv_test.json")["field_cer_by_light"]
rows = []
for m, lab in (("None", "No processing"), ("CLAHE", "CLAHE"), ("LIME", "LIME"), ("CLAHE + NLM", "CLAHE + NLM"),
               ("LIME + NLM", "LIME + NLM"), ("NLM before LIME", "NLM before LIME"),
               ("LIME + gain-aware (ours)", "LIME + gain-aware NLM" + OURS)):
    rows.append(row(lab, f"{lol['ssim'][m]:.3f}", f"{lol['psnr'][m]:.2f}", f"{lol['time'][m]:.2f}", f"{mv[m]['low']:.1f}",
                    f"{mv[m]['normal']:.1f}"))
write("lowlight.tex", rows)

rows = []
det = load("real_midv_test.json")["detection"]
for m, lab in (("P1 detect, no enhancement", "P1 contour"), ("P2 detect, no enhancement", "P2 Hough"),
               ("Fusion detect, no enhancement", "Fusion" + OURS)):
    lo, no = det["low"][m], det["normal"][m]
    rows.append(row(lab, r3(lo["ji"]), f"{100 * lo['ji90']:.1f}", f"{100 * lo['wrong']:.1f}",
                    r3(no["ji"]), f"{100 * no['ji90']:.1f}", f"{100 * no['wrong']:.1f}"))
write("midv_detect.tex", rows)

# ---------------------------------------------------------------- all three artifacts, simulated set
sim = load("test_results.json")
c, t = sim["combined_cer"], sim["combined_time"]
rows = []
groups = ((("No processing", "No processing"), ("Auto: rect only", "Rectify only"),
           ("Auto: rect>LL (no shadow step)", "Rectify + low light"), ("Auto: rect>shadow (no low-light step)", "Rectify + shadow")),
          (("Auto: rect>LL>shadow, no denoise", r"Low light $\rightarrow$ shadow, no NLM"),
           ("Auto: rect>shadow>LL", r"Shadow $\rightarrow$ low light"),
           ("Auto: rect>LL>shadow", r"Low light $\rightarrow$ shadow"),
           ("Auto: rect>LL>shadow, baselines", r"Low light $\rightarrow$ shadow, baseline stages")),
          (("P1: rect>LL>shadow", r"P1 detection, low light $\rightarrow$ shadow"),
           ("P2: rect>LL>shadow", r"P2 detection, low light $\rightarrow$ shadow")))
for gi, g in enumerate(groups):
    if gi:
        rows.append(r"\midrule")
    for m, lab in g:
        rows.append(row(lab, f"{c[m]:.1f}", f"{t[m]:.2f}"))
write("sim_combined.tex", rows)
