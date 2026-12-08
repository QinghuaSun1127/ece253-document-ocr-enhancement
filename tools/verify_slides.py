"""Cross-check: every headline number on the slides against the result files on disk."""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent.parent
R = root / "results"


def text(slide):
    h = (root / "deck" / "project" / "slides" / f"{slide}.html").read_text(encoding="utf-8")
    h = re.sub(r"<aside>.*?</aside>", "", h, flags=re.S)
    h = re.sub(r'alt="[^"]*"', "", h)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))


checks = []          # (slide, label, expected string)


def want(slide, label, s):
    checks.append((slide, label, s))


sd = json.load(open(R / "real_smartdoc_test.json", encoding="utf-8"))
for m, name in (("P1 contour", "P1"), ("P2 Hough", "P2"), ("Fusion (ours)", "Fusion")):
    o = sd["overall"][m]
    want("perspective", f"{name} mean JI", f"{o['ji']:.3f}")
    want("perspective", f"{name} JI>=0.9", f"{100 * o['ji90']:.1f}%")
    want("perspective", f"{name} wrong", f"{100 * o['wrong']:.1f}%")
    want("perspective", f"{name} time", f"{o['time']:.2f}")
    for b in range(1, 6):
        want("perspective", f"{name} desk {b}", f"{sd['mean_ji_by_background'][m][f'background0{b}']:.2f}")
want("perspective", "frames", f"{sd['n_frames']:,}")
bs = sd["bootstrap_over_documents_mean_ji"]
want("perspective", "fusion - P1", f"+{bs['fusion minus P1 contour'][0]:.3f}")
want("perspective", "fusion - P2", f"+{bs['fusion minus P2 Hough'][0]:.2f}")
for m, lab in (("Fusion (ours)", "three views"), ("Fusion - chroma view", "- chroma"), ("Fusion - second view", "- both extra"),
               ("Fusion - mean term", "- mean"), ("Fusion - min term", "- min"), ("Fusion - area term", "- area")):
    o = sd["overall"][m]
    want("backup1", f"{lab} JI", f"{o['ji']:.3f}")
    want("backup1", f"{lab} wrong", f"{100 * o['wrong']:.1f}%")
    want("backup1", f"{lab} none", f"{100 * o['none']:.1f}%")
    want("backup1", f"{lab} desk 4", f"{sd['mean_ji_by_background'][m]['background04']:.2f}")
want("backup1", "chroma view gain", f"+{bs['fusion minus Fusion - chroma view'][0]:.3f}")

mv = json.load(open(R / "real_midv_test.json", encoding="utf-8"))
for m, name in (("P1 detect, no enhancement", "P1"), ("P2 detect, no enhancement", "P2"),
                ("Fusion detect, no enhancement", "Fusion")):
    # the JSON keeps 4 decimals, so round half up from that text (0.9075 is 0.908 on the slide; the exact mean is 0.90753)
    ji = Decimal(str(mv["detection"]["low"][m]["ji"])).quantize(Decimal("0.001"), ROUND_HALF_UP)
    want("perspective", f"{name} dark JI", str(ji))
for m in ("None", "CLAHE", "LIME", "CLAHE + NLM", "LIME + NLM", "LIME + gain-aware (ours)"):
    want("lowlight", f"MIDV CER {m}", f"{mv['field_cer_by_light'][m]['low']:.1f}")
want("lowlight", "normal-light reference", f"{mv['field_cer_by_light']['None']['normal']:.0f}%")

df = pd.read_csv(R / "real_sdqa_test.csv")
df["grp"] = df.light.map(lambda x: "even" if x in ("L1", "L2") else "shadow")
tab = df.pivot_table(index="method", columns="grp", values="cer")
tab["all"] = df.groupby("method").cer.mean()
tab["time"] = df.groupby("method").time.mean()
for m, lab in (("Fusion rectify", "rectify only"), ("Fusion + Sauvola", "Sauvola"), ("Fusion + S1", "S1"),
               ("Fusion + S1 text-scale (ours)", "S1 ts"), ("Fusion + S2", "S2"), ("Fusion + S2 text-scale (ours)", "S2 ts")):
    for c in ("even", "shadow", "all"):
        want("shadow", f"{lab} {c}", f"{tab.loc[m, c]:.1f}")
    want("shadow", f"{lab} time", f"{tab.loc[m, 'time']:.2f}")
for m in ("No processing", "Fusion rectify", "Shadow only (S1, no rectify)", "P1 + S1", "P2 + S1", "Fusion + S1",
          "Fusion + LIME+NLM > S1"):
    want("combined", m, f"{tab.loc[m, 'all']:.1f}%")
want("combined", "median", f"{df[df.method == 'Fusion + S1'].cer.median():.1f}%")
want("perspective", "CER P1+S1", f"{tab.loc['P1 + S1', 'all']:.1f}")
want("perspective", "CER P2+S1", f"{tab.loc['P2 + S1', 'all']:.1f}")
want("perspective", "CER fusion+S1", f"{tab.loc['Fusion + S1', 'all']:.1f}")
want("conclusion", "shadow before", f"{tab.loc['Fusion rectify', 'shadow']:.1f}%")
want("conclusion", "shadow after", f"{tab.loc['Fusion + S1', 'shadow']:.1f}%")
want("conclusion", "pipeline CER", f"{tab.loc['Fusion + LIME+NLM > S1', 'all']:.1f}%")

sim = json.load(open(R / "test_results.json", encoding="utf-8"))["combined_cer"]
want("combined", "sim none", f"{sim['No processing']:.1f}%")
want("combined", "sim best", f"{sim['Auto: rect>LL>shadow, baselines']:.1f}%")
want("combined", "sim reverse order", f"{sim['Auto: rect>shadow>LL']:.1f}%")

bad = 0
cache = {}
for slide, label, s in checks:
    t = cache.setdefault(slide, text(slide))
    ok = s in t
    bad += not ok
    if not ok:
        print(f"MISSING  {slide:12s} {label:28s} expected {s}")
print(f"{len(checks) - bad} of {len(checks)} slide numbers match the result files")
for f in ("real_lol_test.json", "real_kligler_test.json"):
    print(f, json.dumps(json.load(open(R / f, encoding="utf-8")))[:900])
