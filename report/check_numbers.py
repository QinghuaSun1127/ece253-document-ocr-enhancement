"""Cross-check the numbers in the running text of report.tex against the result files.

    python report/check_numbers.py [results_dir]

1. Forward: each headline claim, computed here from the result files, must appear in the text.
2. Reverse: every decimal number in the text must be a value that occurs in the result files
   (at 1, 2 or 3 decimals, as a fraction or as a percentage) or a declared constant of the methods.
The tables are not checked here: make_tables.py writes them from the same files.
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"


def load(name):
    return json.load(open(R / name, encoding="utf-8"))


tex = (HERE / "report.tex").read_text(encoding="utf-8")
body = tex[tex.index(r"\begin{abstract}"):tex.index(r"\bibliographystyle")]
body = re.sub(r"(?m)(?<!\\)%.*$", "", body)                                   # comments
body = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", " ", body, flags=re.S)
body = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", " ", body, flags=re.S)
body = re.sub(r"\\(includegraphics|label|ref|cite|url|nolinkurl|href)(\[[^\]]*\])?\{[^}]*\}", " ", body)
flat = re.sub(r"\s+", " ", body.replace("$", "").replace("~", " ").replace("\\%", "%").replace("\\,", ""))

sd, mv, lol, kl, sim = (load("real_smartdoc_test.json"), load("real_midv_test.json"), load("real_lol_test.json"),
                        load("real_kligler_test.json"), load("test_results.json"))
sq = load("real_sdqa_test.json")
df = pd.read_csv(R / "real_sdqa_test.csv", keep_default_na=False)
df["grp"] = df.light.map(lambda x: "even" if x in ("L1", "L2") else "shadow")
by_light = df.pivot_table(index="method", columns="light", values="cer")
by_grp = df.pivot_table(index="method", columns="grp", values="cer")
mean, med, tim = df.groupby("method").cer.mean(), df.groupby("method").cer.median(), df.groupby("method").time.mean()
f1 = df[df.method == "Fusion + S1"]

want = []


def w(label, s):
    want.append((label, s))


# ---- SmartDoc-QA
w("no processing, all", f"{mean['No processing']:.1f}%")
w("fusion + S1, all", f"{mean['Fusion + S1']:.1f}%")
w("fusion + S1, median", f"{med['Fusion + S1']:.1f}%")
w("rectify only, all", f"{mean['Fusion rectify']:.1f}%")
w("rectify only, shadow", f"{by_grp.loc['Fusion rectify', 'shadow']:.1f}%")
w("rectify only, even", f"{by_grp.loc['Fusion rectify', 'even']:.1f}%")
w("no processing, even", f"{by_grp.loc['No processing', 'even']:.1f}%")
w("no processing, shadow", f"{by_grp.loc['No processing', 'shadow']:.1f}%")
w("S1, shadow", f"{by_grp.loc['Fusion + S1', 'shadow']:.1f}%")
w("S1, even", f"{by_grp.loc['Fusion + S1', 'even']:.1f}%")
w("shadow only", f"{mean['Shadow only (S1, no rectify)']:.1f}%")
w("P1 + S1", f"{mean['P1 + S1']:.1f}%")
w("P2 + S1", f"{mean['P2 + S1']:.1f}%")
w("P1 + S1 at L3", f"{by_light.loc['P1 + S1', 'L3']:.1f}%")
w("LIME+NLM > S1", f"{mean['Fusion + LIME+NLM > S1']:.1f}%")
w("LIME+NLM without S1", f"{mean['Fusion + LIME+NLM']:.1f}%")
w("all ours", f"{mean['Fusion + gain-aware > S1 text-scale (all ours)']:.1f}%")
w("S1 text-scale", f"{mean['Fusion + S1 text-scale (ours)']:.1f}%")
w("Sauvola", f"{mean['Fusion + Sauvola']:.1f}%")
for l in ("L1", "L2", "L3", "L4", "L5"):
    w(f"no shadow stage at {l}", f"{by_light.loc['Fusion rectify', l]:.1f}%")
w("S1 time", f"{tim['Fusion + S1']:.2f}")
w("modern documents", f"{f1[f1.doc <= 10].cer.mean():.1f}%")
w("old documents", f"{f1[f1.doc > 10].cer.mean():.1f}%")
w("Nokia", f"{f1[f1.phone == 'Nok'].cer.mean():.1f}%")
w("Samsung", f"{f1[f1.phone != 'Nok'].cer.mean():.1f}%")
w("no processing, frontal", f"{sq['cer_by_view']['No processing']['frontal']:.1f}%")
w("no processing, tilted", f"{sq['cer_by_view']['No processing']['tilted']:.1f}%")
w("n shadow photos", str(int((df[df.method == 'Fusion + S1'].grp == 'shadow').sum())))
w("n even photos", str(int((df[df.method == 'Fusion + S1'].grp == 'even').sum())))

# ---- SmartDoc 2015
o = sd["overall"]
for m in ("P1 contour", "P2 Hough", "Fusion (ours)", "Fusion - chroma view", "Fusion - second view", "Fusion - min term"):
    w(f"JI {m}", f"{o[m]['ji']:.3f}")
for m in ("P1 contour", "P2 Hough", "Fusion (ours)", "Fusion - min term"):
    w(f"wrong {m}", f"{100 * o[m]['wrong']:.1f}%")
w("fusion time", f"{o['Fusion (ours)']['time']:.2f}")
w("P1 time", f"{o['P1 contour']['time']:.2f}")
b = sd["bootstrap_over_documents_mean_ji"]
for key in ("fusion minus P1 contour", "fusion minus P2 Hough"):
    for v in b[key]:
        w(f"bootstrap {key}", f"{v:.3f}")
for m in ("P1 contour", "P2 Hough", "Fusion (ours)"):
    w(f"desk 5 {m}", f"{sd['mean_ji_by_background'][m]['background05']:.2f}")
w("desk 4 P1", f"{sd['mean_ji_by_background']['P1 contour']['background04']:.2f}")
w("desk 4 fusion", f"{sd['mean_ji_by_background']['Fusion (ours)']['background04']:.2f}")
w("desk 4 without chroma", f"{sd['mean_ji_by_background']['Fusion - chroma view']['background04']:.2f}")
w("frames", f"{sd['n_frames']:,}")

# ---- LOL
a = lol["all_heldout"]
for m in ("None", "CLAHE", "LIME", "CLAHE + NLM", "LIME + NLM", "NLM before LIME", "LIME + gain-aware (ours)"):
    w(f"LOL SSIM {m}", f"{a['ssim'][m]:.3f}")
w("LOL PSNR LIME+NLM", f"{a['psnr']['LIME + NLM']:.2f}")
w("LOL PSNR ours", f"{a['psnr']['LIME + gain-aware (ours)']:.2f}")
w("LOL time LIME+NLM", f"{a['time']['LIME + NLM']:.2f}")
w("LOL time ours", f"{a['time']['LIME + gain-aware (ours)']:.2f}")
for v in lol["bootstrap_uniform_minus_no_denoise"]["ssim"]:
    w("LOL NLM gain", f"{v:.3f}")
for v in lol["bootstrap_ours_minus_uniform"]["ssim"]:
    w("LOL ours gain", f"{v:.3f}")
w("pairs", str(lol["n_pairs"]))

# ---- MIDV-2019
fc = mv["field_cer_by_light"]
w("MIDV none low", f"{fc['None']['low']:.1f}%")
w("MIDV none normal", f"{fc['None']['normal']:.1f}%")
w("MIDV LIME+NLM low", f"{fc['LIME + NLM']['low']:.1f}%")
w("MIDV ours low", f"{fc['LIME + gain-aware (ours)']['low']:.1f}%")
w("MIDV fusion detect", f"{fc['Fusion detect + LIME + NLM']['low']:.1f}%")
w("MIDV P2 detect", f"{fc['P2 detect + LIME + NLM']['low']:.1f}%")
w("MIDV P1 detect", f"{fc['P1 detect + LIME + NLM']['low']:.1f}%")
bm = mv["bootstrap_over_documents"]
for v in bm["[low light, CER] None minus LIME + NLM"]:
    w("MIDV LIME+NLM gain", f"{v:.1f}")
r3 = lambda x: str(Decimal(str(x)).quantize(Decimal("0.001"), ROUND_HALF_UP))
w("MIDV JI fusion low", r3(mv["detection"]["low"]["Fusion detect, no enhancement"]["ji"]))
w("MIDV JI P2 low", r3(mv["detection"]["low"]["P2 detect, no enhancement"]["ji"]))
w("MIDV JI gray only low", r3(mv["detection"]["low"]["Fusion - views"]["ji"]))
w("MIDV JI fusion tilt", r3(mv["detection"]["normal"]["Fusion detect, no enhancement"]["ji"]))
w("MIDV median gray", f"{mv['median_gray']['low']:.0f} of 255")

# ---- Kligler
kb = kl["bootstrap_over_documents"]
w("Kligler SSIM loss", f"{kb['ssim: S1 closing minus ours'][0]:.3f}")
w("Kligler PSNR loss", f"{kb['psnr: S1 closing minus ours'][0]:.1f}")
w("Kligler S2 CER loss", f"{-kb['cer: S2 percentile minus ours'][0]:.1f}")
w("Kligler photos with transcript", str(kl["n_ocr_photos"]))

# ---- simulated set
c = sim["combined_cer"]
for m in ("Auto: rect>LL (no shadow step)", "Auto: rect>shadow (no low-light step)", "Auto: rect>LL>shadow, no denoise",
          "Auto: rect>shadow>LL", "Auto: rect>LL>shadow", "Auto: rect>LL>shadow, baselines"):
    w(f"sim {m}", f"{c[m]:.1f}%")
for v in sim["combined_bootstrap_order"]:
    w("sim order", f"{v:.1f}")
pa = sim["persp_cer_by_angle"]
for k in ("a00_none", "a25_none", "a45_none"):
    w(f"sim tilt {k}", f"{pa[k]['No rectification']:.1f}%")
w("sim 5 lux", f"{sim['lowlight_cer']['a00_lux05']['LIME + NLM']:.1f}%")

bad = 0
for label, s in want:
    if s not in flat:
        bad += 1
        print(f"MISSING  {label:34s} expected {s}")
print(f"forward: {len(want) - bad} of {len(want)} claims found in the text")

# ---------------------------------------------------------------- reverse check
pool = set()


def add(v):
    if isinstance(v, bool) or v != v:
        return
    for x in (v, 100 * v, -v, -100 * v):
        for nd in (0, 1, 2, 3):
            pool.add(f"{abs(x):.{nd}f}")
            pool.add(str(abs(Decimal(str(round(x, 6))).quantize(Decimal(1).scaleb(-nd), ROUND_HALF_UP))))


def walk(o):
    if isinstance(o, dict):
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
    elif isinstance(o, (int, float)):
        add(o)


for name in ("real_smartdoc_test.json", "real_midv_test.json", "real_lol_test.json", "real_kligler_test.json",
             "real_sdqa_test.json", "test_results.json", "params_real.json", "params.json"):
    walk(load(name))
for t in (by_light, by_grp):
    for v in t.values.ravel():
        add(float(v))
for s in (mean, med, tim):
    for v in s.values:
        add(float(v))
for sub in (f1[f1.doc <= 10], f1[f1.doc > 10], f1[f1.phone == "Nok"], f1[f1.phone != "Nok"],
            f1[f1.angle == "a0_b0"], f1[f1.angle != "a0_b0"]):
    add(float(sub.cer.mean()))
add(o["P1 contour"]["time"])

# constants of the methods and of the protocol that are not results
CONST = {"0.95", "0.05", "0.02", "0.2", "0.4", "1.25", "97.5", "5.4", "0.9", "0.5", "1.0", "2.4", "4.0", "3.2", "0.8",
         "0.47", "0.27", "0.7", "1.2",
         "3.12", "5.1", "0.26"}        # software versions: Python, OpenCV, scikit-image
unknown = []
for m in re.finditer(r"(?<![\w.])\d+\.\d+(?![\w])", flat):
    tok = m.group(0)
    if tok not in pool and tok not in CONST:
        unknown.append((tok, flat[max(0, m.start() - 60):m.end() + 30]))
for tok, ctx in unknown:
    print(f"UNKNOWN  {tok:8s} ...{ctx}...")
print(f"reverse: {len(unknown)} decimal numbers in the text are not in the result files")
