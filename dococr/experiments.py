"""Experiments from Section 6 of the proposal.

Parameters are chosen on the 12 development pages only; the 12 held-out test pages are then
evaluated once with everything frozen.

  python -m dococr.experiments tune_shadow | tune_persp | tune_lowlight | tune_combined
  python -m dococr.experiments test
  python -m dococr.experiments all          (runs every stage in order)
"""
import itertools
import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import perspective
from .common import DATA, RESULTS, imread, load_manifest, paired_bootstrap, save_json
from .pipeline import run_task

N_PROC = 20
PARAMS_FILE = RESULTS / "params.json"


def load_params():
    if PARAMS_FILE.exists():
        return json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    return {}


def update_params(**kw):
    p = load_params()
    p.update(kw)
    save_json(PARAMS_FILE, p)
    return p


def entries(split, pred=lambda e: True):
    root = str(DATA / "sim" / split)
    return root, [e for e in load_manifest(root) if pred(e)]


def run(split, pred, specs, pool, edge=None):
    """The edge front-end of the page detector is a per-dataset parameter (see tune_edge)."""
    root, es = entries(split, pred)
    edge = edge or load_params().get("edge")
    tasks = [dict(root=root, entry=e, spec=s, edge=edge) for e in es for s in specs]
    return pd.DataFrame(pool.map(run_task, tasks, chunksize=2))


WELL = lambda e: e["light"] == "well"
LOW_FRONT = lambda e: e["cond"] in ("a00_lux20", "a00_lux05")
COMBINED = lambda e: e["cond"] == "a25_hard_lux20"


# ----------------------------------------------------------------------------- shadow
def shadow_specs(p):
    s = p["shadow"]
    return [
        dict(name="No correction", steps=[]),
        dict(name="S1 closing", steps=[("shadow", dict(method="S1", w=s["S1_w"]))]),
        dict(name="S1 + text-scale (ours)", steps=[("shadow", dict(method="S1", w=s["S1_w"], alpha=s["S1_alpha"]))]),
        dict(name="S2 percentile", steps=[("shadow", dict(method="S2", w=s["S2_w"]))]),
        dict(name="S2 + text-scale (ours)", steps=[("shadow", dict(method="S2", w=s["S2_w"], alpha=s["S2_alpha"]))]),
        dict(name="Sauvola", steps=[("shadow", dict(method="sauvola", w=s["sauvola_w"]))]),
    ]


def tune_shadow(pool):
    specs = []
    for w in (9, 15, 25, 41, 61, 91):
        specs.append(dict(name=f"S1|w|{w}", steps=[("shadow", dict(method="S1", w=w))]))
    for w in (8, 12, 16, 24, 32, 64, 128):
        specs.append(dict(name=f"S2|w|{w}", steps=[("shadow", dict(method="S2", w=w))]))
    for w in (15, 25, 41, 61):
        specs.append(dict(name=f"sauvola|w|{w}", steps=[("shadow", dict(method="sauvola", w=w))]))
    df = run("dev", WELL, specs, pool)
    best = {}
    tab = df.groupby("name")["cer"].mean()
    for m in ("S1", "S2", "sauvola"):
        sub = tab[[n for n in tab.index if n.startswith(m + "|w|")]]
        best[f"{m}_w"] = int(sub.idxmin().split("|")[-1])
    # text-scale factor alpha, with the tuned fixed window as fallback
    specs = []
    for a in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        specs.append(dict(name=f"S1|a|{a}", steps=[("shadow", dict(method="S1", w=best["S1_w"], alpha=a))]))
    for a in (0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
        specs.append(dict(name=f"S2|a|{a}", steps=[("shadow", dict(method="S2", w=best["S2_w"], alpha=a))]))
    df2 = run("dev", WELL, specs, pool)
    tab2 = df2.groupby("name")["cer"].mean()
    for m in ("S1", "S2"):
        sub = tab2[[n for n in tab2.index if n.startswith(m + "|a|")]]
        best[f"{m}_alpha"] = float(sub.idxmin().split("|")[-1])
    pd.concat([df, df2]).to_csv(RESULTS / "dev_shadow_grid.csv", index=False)
    print(pd.concat([tab, tab2]).round(3).to_string())
    print("chosen:", best)
    update_params(shadow=best)


# ----------------------------------------------------------------------------- perspective
def tune_edge(pool):
    """Edge thresholds of the shared front-end, chosen for the two BASELINES on dev photos."""
    specs = [dict(name=m, rect=m, ocr=False, steps=[]) for m in ("P1", "P2")]
    best, best_val = None, -1.0
    for pct, floor in itertools.product((75.0, 91.0, 97.5), (8.0, 16.0, 32.0, 64.0, 128.0)):
        cfg = dict(pct=pct, floor=floor)
        df = run("dev", lambda e: True, specs, pool, edge=cfg)
        ok = (df["corner_err"].fillna(1.0) < 0.02).groupby(df["name"]).mean()
        print(f"pct {pct} floor {floor}: P1 {100 * ok['P1']:.1f} P2 {100 * ok['P2']:.1f}", flush=True)
        if ok.mean() > best_val:
            best_val, best = float(ok.mean()), cfg
    print("edge front-end chosen on dev photos (mean success of P1 and P2):", best, round(best_val, 4))
    update_params(edge=best)


def _pool_worker(task):
    root, e, edge = task
    if edge:
        perspective.EDGE.update(edge)
    img = imread(f"{root}/{e['file']}")
    scale, cands = perspective.pool_candidates(img)
    gt = np.array(e["corners"])
    out = []
    for q, parts in cands:
        err = perspective.corner_error(q / scale, gt, img.shape)
        out.append(dict(parts, err=err))
    return e["file"], out


def tune_persp(pool):
    """Grid-search the fusion weights and threshold on dev photos (all 12 conditions)."""
    root, es = entries("dev")
    edge = load_params().get("edge")
    pooled = dict(pool.map(_pool_worker, [(root, e, edge) for e in es], chunksize=2))
    grid = [0.0, 0.1, 0.2, 0.35, 0.5]
    best, best_val = None, -1
    for wm, wn, wa, ws in itertools.product(grid, grid, [0.0, 0.1, 0.2], grid):
        tot = wm + wn + wa + ws
        if tot <= 0:
            continue
        for tau in (0.3, 0.4, 0.5, 0.6, 0.7):
            ok = wrong = 0
            for cands in pooled.values():
                if not cands:
                    continue
                sc = [(wm * c["mean"] + wn * c["min"] + wa * c["area"] + ws * c["stab"]) / tot for c in cands]
                i = int(np.argmax(sc))
                if sc[i] >= tau:
                    if cands[i]["err"] < 0.02:
                        ok += 1
                    else:
                        wrong += 1
            val = ok - 2.0 * wrong      # a wrong quadrilateral is worse than no warp
            if val > best_val:
                best_val, best = val, dict(w_mean=wm / tot, w_min=wn / tot, w_area=wa / tot,
                                           w_stab=ws / tot, tau=tau, dev_ok=ok, dev_wrong=wrong)
    print("fusion weights:", best, "of", len(pooled), "dev photos")
    update_params(persp={k: v for k, v in best.items()})


def persp_weights(p):
    return {k: p["persp"][k] for k in ("w_mean", "w_min", "w_area", "w_stab", "tau")}


# ----------------------------------------------------------------------------- low light
def lowlight_specs(p):
    L = p["lowlight"]
    cl, ga = dict(method="clahe", clip=L["clip"]), dict(method="lime", gamma=L["gamma"])
    return [
        dict(name="None", steps=[]),
        dict(name="CLAHE", steps=[("lowlight", dict(cl, denoise="none"))]),
        dict(name="LIME", steps=[("lowlight", dict(ga, denoise="none"))]),
        dict(name="CLAHE + NLM", steps=[("lowlight", dict(cl, denoise="nlm", k_uniform=L["k_clahe"]))]),
        dict(name="LIME + NLM", steps=[("lowlight", dict(ga, denoise="nlm", k_uniform=L["k_lime"]))]),
        dict(name="NLM before LIME", steps=[("lowlight", dict(ga, denoise="pre", k_uniform=L["k_pre"]))]),
        dict(name="LIME + gain-aware (ours)", steps=[("lowlight", dict(ga, denoise="gain", k_weak=L["k_weak"],
                                                                    k_strong=L["k_strong"], g0=L["g0"]))]),
    ]


def tune_lowlight(pool):
    best = {}
    specs = [dict(name=f"clahe|{c}", steps=[("lowlight", dict(method="clahe", clip=c))]) for c in (1.0, 1.5, 2.0, 3.0, 4.0)]
    specs += [dict(name=f"lime|{g}", steps=[("lowlight", dict(method="lime", gamma=g))]) for g in (0.5, 0.65, 0.8, 1.0)]
    df = run("dev", LOW_FRONT, specs, pool)
    tab = df.groupby("name")["cer"].mean()
    best["clip"] = float(tab[[n for n in tab.index if n.startswith("clahe")]].idxmin().split("|")[1])
    best["gamma"] = float(tab[[n for n in tab.index if n.startswith("lime")]].idxmin().split("|")[1])
    cl, ga = dict(method="clahe", clip=best["clip"]), dict(method="lime", gamma=best["gamma"])
    ks = (0.8, 1.2, 1.6, 2.0, 2.6, 3.2, 4.0, 5.0)
    specs = [dict(name=f"kclahe|{k}", steps=[("lowlight", dict(cl, denoise="nlm", k_uniform=k))]) for k in ks]
    specs += [dict(name=f"klime|{k}", steps=[("lowlight", dict(ga, denoise="nlm", k_uniform=k))]) for k in ks]
    specs += [dict(name=f"kpre|{k}", steps=[("lowlight", dict(ga, denoise="pre", k_uniform=k))]) for k in ks]
    for kw, kst, g0 in itertools.product((0.8, 1.6, 2.4), (2.6, 4.0, 6.0), (1.5, 2.5, 4.0)):
        specs.append(dict(name=f"gain|{kw}|{kst}|{g0}",
                          steps=[("lowlight", dict(ga, denoise="gain", k_weak=kw, k_strong=kst, g0=g0))]))
    df2 = run("dev", LOW_FRONT, specs, pool)
    tab2 = df2.groupby("name")["cer"].mean()
    for key, pre in (("k_clahe", "kclahe"), ("k_lime", "klime"), ("k_pre", "kpre")):
        best[key] = float(tab2[[n for n in tab2.index if n.startswith(pre + "|")]].idxmin().split("|")[1])
    g = tab2[[n for n in tab2.index if n.startswith("gain|")]].idxmin().split("|")
    best.update(k_weak=float(g[1]), k_strong=float(g[2]), g0=float(g[3]))
    pd.concat([df, df2]).to_csv(RESULTS / "dev_lowlight_grid.csv", index=False)
    print(pd.concat([tab, tab2]).round(2).to_string())
    print("chosen:", best)
    update_params(lowlight=best)


# ----------------------------------------------------------------------------- combined
def combined_specs(p, rect_modes=("fusion", "gt")):
    s, L = p["shadow"], p["lowlight"]
    w = persp_weights(p)
    sh_ours = ("shadow", dict(method="S1", w=s["S1_w"], alpha=s["S1_alpha"]))
    sh_base = ("shadow", dict(method="S1", w=s["S1_w"]))
    ll_ours = ("lowlight", dict(method="lime", gamma=L["gamma"], denoise="gain", k_weak=L["k_weak"],
                                k_strong=L["k_strong"], g0=L["g0"]))
    ll_base = ("lowlight", dict(method="lime", gamma=L["gamma"], denoise="nlm", k_uniform=L["k_lime"]))
    ll_plain = ("lowlight", dict(method="lime", gamma=L["gamma"], denoise="none"))
    specs = [dict(name="No processing", rect="none", steps=[])]
    for r in rect_modes:
        tag = "Auto" if r == "fusion" else "GT"
        base = dict(rect=r, weights=w)
        specs += [
            dict(base, name=f"{tag}: rect only", steps=[]),
            dict(base, name=f"{tag}: rect>LL>shadow", steps=[ll_ours, sh_ours]),
            dict(base, name=f"{tag}: rect>shadow>LL", steps=[sh_ours, ll_ours]),
            dict(base, name=f"{tag}: rect>LL (no shadow step)", steps=[ll_ours]),
            dict(base, name=f"{tag}: rect>shadow (no low-light step)", steps=[sh_ours]),
            dict(base, name=f"{tag}: rect>LL>shadow, baselines", steps=[ll_base, sh_base]),
            dict(base, name=f"{tag}: rect>LL>shadow, no denoise", steps=[ll_plain, sh_ours]),
        ]
    specs += [dict(name="P1: rect>LL>shadow", rect="P1", steps=[ll_ours, sh_ours]),
              dict(name="P2: rect>LL>shadow", rect="P2", steps=[ll_ours, sh_ours])]
    return specs


def tune_combined(pool):
    p = load_params()
    df = run("dev", COMBINED, combined_specs(p), pool)
    tab = df.groupby("name")["cer"].mean()
    print(tab.round(2).to_string())
    order = "LL>shadow" if tab["GT: rect>LL>shadow"] <= tab["GT: rect>shadow>LL"] else "shadow>LL"
    df.to_csv(RESULTS / "dev_combined.csv", index=False)
    print("order chosen on dev:", order)
    update_params(order=order)


# ----------------------------------------------------------------------------- held-out test
def test(pool):
    p = load_params()
    w = persp_weights(p)
    out = {}

    # E1 shadow, manual-corner rectification, well-lit photos
    df = run("test", WELL, shadow_specs(p), pool)
    df["shadow"] = df["cond"].str.split("_").str[1]
    df.to_csv(RESULTS / "test_shadow.csv", index=False)
    out["shadow_cer"] = df.pivot_table(index="name", columns="shadow", values="cer").round(3).to_dict()
    out["shadow_time"] = df.groupby("name")["time"].mean().round(3).to_dict()
    stats = {}
    for base, ours in (("S1 closing", "S1 + text-scale (ours)"), ("S2 percentile", "S2 + text-scale (ours)")):
        for sh in ("soft", "hard"):
            a = df[(df.name == base) & (df["shadow"] == sh)].groupby("page")["cer"].mean()
            b = df[(df.name == ours) & (df["shadow"] == sh)].groupby("page")["cer"].mean()
            stats[f"{base} - ours, {sh}"] = paired_bootstrap(a.values, b.loc[a.index].values)
    out["shadow_bootstrap"] = stats

    # E2 perspective: detection on all 12 conditions (no OCR), then OCR on well-lit no-shadow photos
    det_specs = [dict(name=m, rect=m, weights=w, ocr=False, steps=[]) for m in ("P1", "P2", "fusion")]
    det_specs += [dict(name=f"fusion -{a}", rect="fusion", weights=w, ablate=a, ocr=False, steps=[])
                  for a in ("mean", "min", "area", "stab", "views")]
    dd = run("test", lambda e: True, det_specs, pool)
    dd["success"] = dd["corner_err"].fillna(1.0) < 0.02
    dd["wrong"] = dd["detected"].fillna(False).astype(bool) & ~dd["success"]
    dd.to_csv(RESULTS / "test_perspective.csv", index=False)

    def group(c):
        if "lux" in c:
            return "combined (25 deg + hard + ~20 lux)" if "hard" in c else "low light (front)"
        return {"none": "well-lit, no shadow", "soft": "soft shadow", "hard": "hard shadow"}[c.split("_")[1]]
    dd["group"] = dd["cond"].map(group)
    out["persp_success"] = (100 * dd.pivot_table(index="name", columns="group", values="success")).round(1).to_dict()
    out["persp_overall"] = (100 * dd.groupby("name")["success"].mean()).round(1).to_dict()
    out["persp_wrong"] = (100 * dd.groupby("name")["wrong"].mean()).round(1).to_dict()
    out["persp_time_ms"] = (1000 * dd.groupby("name")["time"].mean()).round(1).to_dict()
    out["persp_median_err_pct"] = (100 * dd[dd.success].groupby("name")["corner_err"].median()).round(3).to_dict()
    a = dd[dd.name == "P1"].groupby("page")["success"].mean()
    b = dd[dd.name == "fusion"].groupby("page")["success"].mean()
    out["persp_bootstrap_fusion_minus_P1"] = paired_bootstrap(100 * b.values, 100 * a.loc[b.index].values)
    a2 = dd[dd.name == "P2"].groupby("page")["success"].mean()
    out["persp_bootstrap_fusion_minus_P2"] = paired_bootstrap(100 * b.values, 100 * a2.loc[b.index].values)
    ocr_specs = [dict(name="No rectification", rect="none", steps=[]),
                 dict(name="P1", rect="P1", steps=[]), dict(name="P2", rect="P2", steps=[]),
                 dict(name="Fusion (ours)", rect="fusion", weights=w, steps=[]),
                 dict(name="Manual corners", rect="gt", steps=[])]
    do = run("test", lambda e: e["light"] == "well" and e["shadow"] == "none", ocr_specs, pool)
    do.to_csv(RESULTS / "test_perspective_ocr.csv", index=False)
    out["persp_cer_by_angle"] = do.pivot_table(index="name", columns="cond", values="cer").round(2).to_dict()

    # E3 low light: front-facing ~20 / ~5 lux plus the well-lit bypass check
    specs = [dict(s, quality=True) for s in lowlight_specs(p)]
    dl = run("test", lambda e: e["cond"] in ("a00_lux20", "a00_lux05", "a00_none"), specs, pool)
    dl.to_csv(RESULTS / "test_lowlight.csv", index=False)
    out["lowlight_cer"] = dl.pivot_table(index="name", columns="cond", values="cer").round(2).to_dict()
    low = dl[dl.cond != "a00_none"]
    out["lowlight_psnr"] = low.pivot_table(index="name", columns="cond", values="psnr").round(2).to_dict()
    out["lowlight_ssim"] = low.pivot_table(index="name", columns="cond", values="ssim").round(3).to_dict()
    out["lowlight_time"] = low.groupby("name")["time"].mean().round(2).to_dict()
    stats = {}
    for c in ("a00_lux20", "a00_lux05"):
        a = dl[(dl.name == "LIME + NLM") & (dl.cond == c)].set_index("page")["cer"]
        b = dl[(dl.name == "LIME + gain-aware (ours)") & (dl.cond == c)].set_index("page")["cer"]
        stats[f"LIME+NLM - ours, {c}"] = paired_bootstrap(a.values, b.loc[a.index].values)
    out["lowlight_bootstrap"] = stats

    # E4 combined artifacts
    dc = run("test", COMBINED, combined_specs(p), pool)
    dc.to_csv(RESULTS / "test_combined.csv", index=False)
    out["combined_cer"] = dc.groupby("name")["cer"].mean().round(2).to_dict()
    out["combined_detected_pct"] = (100 * dc[dc.name == "Auto: rect only"]["corner_err"].fillna(1).lt(0.02).mean())
    out["combined_time"] = dc.groupby("name")["time"].mean().round(2).to_dict()
    a = dc[dc.name == "GT: rect>shadow>LL"].set_index("page")["cer"]
    b = dc[dc.name == "GT: rect>LL>shadow"].set_index("page")["cer"]
    out["combined_bootstrap_order"] = paired_bootstrap(a.values, b.loc[a.index].values)
    out["params"] = p
    save_json(RESULTS / "test_results.json", out)
    print(json.dumps(out, indent=1))


STAGES = dict(tune_shadow=tune_shadow, tune_edge=tune_edge, tune_persp=tune_persp, tune_lowlight=tune_lowlight,
              tune_combined=tune_combined, test=test)

if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = list(STAGES)
    with Pool(N_PROC) as pool:
        for name in which:
            print(f"===== {name}")
            STAGES[name](pool)
