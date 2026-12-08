"""Experiments on REAL photographs from public datasets.

  Kligler et al. (CVPR 2018): 300 real photos of 25 documents under hard cast shadows, each with a
      shadow-free photo of the same page.            -> shadow removal
  LOL (Wei et al., BMVC 2018): real low-light / normal-light photo pairs.   -> low-light enhancement
  SmartDoc 2015 Challenge 1: real smartphone video frames with ground-truth page corners.
                                                                           -> perspective
Documents (not photos) are split into development and held-out test groups; parameters are
chosen on development data only.

  python -m dococr.real kligler_tune kligler_test lol_tune lol_test smartdoc_tune smartdoc_test
"""
import itertools
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from . import lowlight, perspective, shadow
from .common import (DATA, RESULTS, cer, imread, normalize_text, ocr, paired_bootstrap, save_json,
                     to_gray01, to_u8)
from .pipeline import affine_fit_metrics, apply_steps

REAL = DATA / "real"
PARAMS = RESULTS / "params_real.json"
N_PROC = 20


def load_params():
    return json.loads(PARAMS.read_text(encoding="utf-8")) if PARAMS.exists() else {}


def update_params(**kw):
    p = load_params()
    p.update(kw)
    save_json(PARAMS, p)
    return p


def resize_max(img, side):
    h, w = img.shape[:2]
    s = side / float(max(h, w))
    if s >= 1:
        return img
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


# ============================================================================= Kligler (shadow)
K_FALLBACK = (91, 128)     # fixed window used when the text height cannot be estimated (S1, S2)
K_WMAX = (451, 600)        # upper clip of the text-scale window (S1, S2)


def kligler_items():
    names = sorted(os.listdir(REAL / "kligler" / "in"))
    docs = sorted({re.sub(r"_\d+\.jpg$", "", n) for n in names})
    dev_docs = set(docs[::2])
    items = []
    for n in names:
        doc = re.sub(r"_\d+\.jpg$", "", n)
        items.append(dict(name=n, doc=doc, split="dev" if doc in dev_docs else "test"))
    return items


def _ocr_usable(text):
    """The shadow-free photo must give enough Latin text for a pseudo-transcript."""
    if len(text) < 150:
        return False
    letters = sum(ch.isascii() and (ch.isalpha() or ch == " ") for ch in text)
    return letters / len(text) > 0.75


def kligler_worker(task):
    item, specs = task
    img = resize_max(imread(REAL / "kligler" / "in" / item["name"]), 1600)
    ref = resize_max(imread(REAL / "kligler" / "gt" / item["name"]), 1600)
    if ref.shape != img.shape:
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    ref_g = to_gray01(ref)
    ref_text = ocr(to_u8(ref_g))
    usable = _ocr_usable(ref_text)
    rows = []
    for spec in specs:
        t0 = time.perf_counter()
        out, _ = shadow.remove_shadow(img, **spec["kw"])
        dt = time.perf_counter() - t0
        row = dict(name=item["name"], doc=item["doc"], method=spec["name"], time=dt, usable=usable)
        if spec["kw"]["method"] != "sauvola":
            row["psnr"], row["ssim"] = affine_fit_metrics(out, ref_g)
        if usable:
            row["cer"] = cer(ocr(to_u8(out)), ref_text)
        rows.append(row)
    return rows


def _run_kligler(split, specs, pool):
    items = [i for i in kligler_items() if i["split"] == split]
    res = pool.map(kligler_worker, [(i, specs) for i in items], chunksize=1)
    return pd.DataFrame([r for rows in res for r in rows])


def kligler_tune(pool):
    # Selection is by SSIM against the shadow-free photo: these pages have no transcript, and
    # an OCR pseudo-transcript is usable for too few of them to tune on.
    specs = [dict(name=f"S1|w|{w}", kw=dict(method="S1", w=w)) for w in (25, 41, 61, 91, 131, 181, 251)]
    specs += [dict(name=f"S1|a|{a}", kw=dict(method="S1", w=K_FALLBACK[0], alpha=a, w_max=K_WMAX[0]))
              for a in (2, 3, 4, 6, 8, 11, 15)]
    specs += [dict(name=f"S2|w|{w}", kw=dict(method="S2", w=w)) for w in (32, 64, 128, 192, 256, 384)]
    specs += [dict(name=f"S2|a|{a}", kw=dict(method="S2", w=K_FALLBACK[1], alpha=a, w_max=K_WMAX[1]))
              for a in (2, 4, 6, 8, 12, 16)]
    specs += [dict(name=f"sauvola|w|{w}", kw=dict(method="sauvola", w=w)) for w in (25, 61)]
    df = _run_kligler("dev", specs, pool)
    df.to_csv(RESULTS / "real_kligler_dev.csv", index=False)
    tab = df.groupby("method").agg(cer=("cer", "mean"), ssim=("ssim", "mean"), psnr=("psnr", "mean"))
    print(tab.round(3).to_string())
    print("dev photos:", df["name"].nunique(), "with usable pseudo-transcript:", df[df.usable]["name"].nunique())
    best = {}
    for key, pre in (("S1_w", "S1|w|"), ("S1_alpha", "S1|a|"), ("S2_w", "S2|w|"), ("S2_alpha", "S2|a|")):
        sub = tab.loc[[n for n in tab.index if n.startswith(pre)], "ssim"]
        best[key] = float(sub.idxmax().split("|")[-1])
    sub = tab.loc[[n for n in tab.index if n.startswith("sauvola|")], "cer"]
    best["sauvola_w"] = float(sub.idxmin().split("|")[-1])
    print("chosen on dev (by SSIM):", best)
    update_params(kligler=best)


def kligler_specs(p):
    k = p["kligler"]
    return [dict(name="No correction", kw=dict(method="none")),
            dict(name="Sauvola", kw=dict(method="sauvola", w=int(k["sauvola_w"]))),
            dict(name="S1 closing", kw=dict(method="S1", w=int(k["S1_w"]))),
            dict(name="S1 + text-scale (ours)", kw=dict(method="S1", w=int(k["S1_w"]), alpha=k["S1_alpha"],
                                                        w_max=K_WMAX[0])),
            dict(name="S2 percentile", kw=dict(method="S2", w=int(k["S2_w"]))),
            dict(name="S2 + text-scale (ours)", kw=dict(method="S2", w=int(k["S2_w"]), alpha=k["S2_alpha"],
                                                        w_max=K_WMAX[1]))]


def kligler_test(pool):
    p = load_params()
    df = _run_kligler("test", kligler_specs(p), pool)
    df.to_csv(RESULTS / "real_kligler_test.csv", index=False)
    out = dict(n_photos=int(df["name"].nunique()), n_docs=int(df["doc"].nunique()),
               n_ocr_photos=int(df[df.usable]["name"].nunique()), n_ocr_docs=int(df[df.usable]["doc"].nunique()))
    tab = df.groupby("method").agg(cer=("cer", "mean"), ssim=("ssim", "mean"), psnr=("psnr", "mean"),
                                   time=("time", "mean"))
    out["table"] = tab.round(3).to_dict()
    stats = {}
    for base, ours in (("S1 closing", "S1 + text-scale (ours)"), ("S2 percentile", "S2 + text-scale (ours)")):
        for metric in ("cer", "ssim", "psnr"):
            d = df[df.usable] if metric == "cer" else df
            a = d[d.method == base].groupby("doc")[metric].mean()
            b = d[d.method == ours].groupby("doc")[metric].mean()
            stats[f"{metric}: {base} minus ours"] = paired_bootstrap(a.values, b.loc[a.index].values)
    out["bootstrap_over_documents"] = stats
    save_json(RESULTS / "real_kligler_test.json", out)
    print(json.dumps(out, indent=1))


# ============================================================================= LOL (low light)
def lol_items():
    items = []
    for split, sub in (("test", ""), ("train", "train_")):
        d = REAL / "lol" / (sub + "low")
        if not d.exists():
            continue
        for n in sorted(os.listdir(d), key=lambda s: int(s.split(".")[0])):
            items.append(dict(name=n, low=str(d / n), high=str(REAL / "lol" / (sub + "high") / n), src=split))
    train = [i for i in items if i["src"] == "train"]
    for i, it in enumerate(train):
        it["split"] = "dev" if i < 60 else ("test" if i < 160 else "unused")
    for it in items:
        if it["src"] == "test":
            it["split"] = "test"
    return items


def lol_worker(task):
    item, specs = task
    img = imread(item["low"])
    ref = to_gray01(imread(item["high"]))
    rows = []
    for spec in specs:
        t0 = time.perf_counter()
        out, _ = lowlight.enhance(img, **spec["kw"])
        dt = time.perf_counter() - t0
        psnr, ssim = affine_fit_metrics(out, ref)
        rows.append(dict(name=item["name"], src=item["src"], method=spec["name"], psnr=psnr, ssim=ssim, time=dt))
    return rows


def _run_lol(split, specs, pool):
    items = [i for i in lol_items() if i["split"] == split]
    res = pool.map(lol_worker, [(i, specs) for i in items], chunksize=2)
    return pd.DataFrame([r for rows in res for r in rows])


def lol_tune(pool):
    specs = [dict(name=f"clahe|{c}", kw=dict(method="clahe", clip=c)) for c in (1.0, 2.0, 3.0, 4.0, 6.0)]
    specs += [dict(name=f"lime|{g}", kw=dict(method="lime", gamma=g)) for g in (0.4, 0.6, 0.8, 1.0)]
    df = _run_lol("dev", specs, pool)
    tab = df.groupby("method")["ssim"].mean()
    best = dict(clip=float(tab[[n for n in tab.index if n.startswith("clahe")]].idxmax().split("|")[1]),
                gamma=float(tab[[n for n in tab.index if n.startswith("lime")]].idxmax().split("|")[1]))
    cl, ga = dict(method="clahe", clip=best["clip"]), dict(method="lime", gamma=best["gamma"])
    ks = (0.5, 0.8, 1.2, 1.6, 2.0, 2.6, 3.2)
    specs = [dict(name=f"kclahe|{k}", kw=dict(cl, denoise="nlm", k_uniform=k)) for k in ks]
    specs += [dict(name=f"klime|{k}", kw=dict(ga, denoise="nlm", k_uniform=k)) for k in ks]
    specs += [dict(name=f"kpre|{k}", kw=dict(ga, denoise="pre", k_uniform=k)) for k in ks]
    for kw_, ks_, g0 in itertools.product((0.5, 1.0, 1.6), (1.6, 2.4, 3.2, 4.0), (2.0, 4.0, 8.0)):
        if ks_ > kw_:
            specs.append(dict(name=f"gain|{kw_}|{ks_}|{g0}",
                              kw=dict(ga, denoise="gain", k_weak=kw_, k_strong=ks_, g0=g0)))
    df2 = _run_lol("dev", specs, pool)
    tab2 = df2.groupby("method")["ssim"].mean()
    for key, pre in (("k_clahe", "kclahe"), ("k_lime", "klime"), ("k_pre", "kpre")):
        best[key] = float(tab2[[n for n in tab2.index if n.startswith(pre + "|")]].idxmax().split("|")[1])
    g = tab2[[n for n in tab2.index if n.startswith("gain|")]].idxmax().split("|")
    best.update(k_weak=float(g[1]), k_strong=float(g[2]), g0=float(g[3]))
    pd.concat([df, df2]).to_csv(RESULTS / "real_lol_dev.csv", index=False)
    print(pd.concat([tab, tab2]).round(4).to_string())
    print("chosen on dev (by SSIM):", best)
    update_params(lol=best)


def lol_specs(p):
    L = p["lol"]
    cl, ga = dict(method="clahe", clip=L["clip"]), dict(method="lime", gamma=L["gamma"])
    return [dict(name="None", kw=dict(method="none")),
            dict(name="CLAHE", kw=dict(cl, denoise="none")),
            dict(name="LIME", kw=dict(ga, denoise="none")),
            dict(name="CLAHE + NLM", kw=dict(cl, denoise="nlm", k_uniform=L["k_clahe"])),
            dict(name="NLM before LIME", kw=dict(ga, denoise="pre", k_uniform=L["k_pre"])),
            dict(name="LIME + NLM", kw=dict(ga, denoise="nlm", k_uniform=L["k_lime"])),
            dict(name="LIME + gain-aware (ours)", kw=dict(ga, denoise="gain", k_weak=L["k_weak"],
                                                          k_strong=L["k_strong"], g0=L["g0"]))]


def lol_test(pool):
    p = load_params()
    df = _run_lol("test", lol_specs(p), pool)
    df.to_csv(RESULTS / "real_lol_test.csv", index=False)
    out = dict(n_pairs=int(df["name"].nunique() if False else len(df) // len(lol_specs(p))))
    out["all_heldout"] = df.groupby("method").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                                                  time=("time", "mean")).round(4).to_dict()
    off = df[df.src == "test"]
    out["official_eval15"] = off.groupby("method").agg(psnr=("psnr", "mean"), ssim=("ssim", "mean")).round(4).to_dict()
    a = df[df.method == "LIME + gain-aware (ours)"].set_index(["src", "name"])
    b = df[df.method == "LIME + NLM"].set_index(["src", "name"]).loc[a.index]
    out["bootstrap_ours_minus_uniform"] = dict(ssim=paired_bootstrap(a["ssim"].values, b["ssim"].values),
                                               psnr=paired_bootstrap(a["psnr"].values, b["psnr"].values))
    c = df[df.method == "LIME"].set_index(["src", "name"]).loc[a.index]
    out["bootstrap_uniform_minus_no_denoise"] = dict(ssim=paired_bootstrap(b["ssim"].values, c["ssim"].values))
    save_json(RESULTS / "real_lol_test.json", out)
    print(json.dumps(out, indent=1))


# ============================================================================= SmartDoc Ch.1 (perspective)
SD_METHODS = [("P1 contour", dict(method="P1")), ("P2 Hough", dict(method="P2")),
              ("Fusion (ours)", dict(method="fusion")),
              ("Fusion - mean term", dict(method="fusion", ablate="mean")),
              ("Fusion - min term", dict(method="fusion", ablate="min")),
              ("Fusion - area term", dict(method="fusion", ablate="area")),
              ("Fusion - stability term", dict(method="fusion", ablate="stab")),
              ("Fusion - second view", dict(method="fusion", ablate="views")),
              ("Fusion - chroma view", dict(method="fusion", ablate="color"))]


def smartdoc_items():
    d = REAL / "smartdoc1" / "test"
    items = []
    for n in sorted(os.listdir(d)):
        if not n.endswith(".avi"):
            continue
        bg, doc = n[:-4].split("_")
        items.append(dict(video=os.path.relpath(d / n), gt=os.path.relpath(d / (n[:-4] + ".gt.xml")), bg=bg, doc=doc,
                          split="dev" if int(doc[-3:]) <= 2 else "test"))
    return items


def _sd_gt(path):
    out = {}
    for f in ET.parse(path).getroot().iter("frame"):
        if f.get("rejected") == "true":
            continue
        pts = {q.get("name"): (float(q.get("x")), float(q.get("y"))) for q in f.findall("point")}
        if len(pts) == 4:
            out[int(f.get("index"))] = np.float32([pts[k] for k in ("tl", "tr", "br", "bl")])
    return out


def sd_jaccard(quad, gt, w=2100.0, h=2970.0):
    """SmartDoc's official measure: Jaccard index of the two quadrilaterals in the page plane."""
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getPerspectiveTransform(np.float32(gt), rect)
    q = cv2.perspectiveTransform(np.float32(quad).reshape(-1, 1, 2), m).reshape(4, 2)
    if not np.isfinite(q).all() or np.abs(q).max() > 1e5 or not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return 0.0
    inter, _ = cv2.intersectConvexConvex(q, rect)
    union = cv2.contourArea(q) + w * h - inter
    return float(inter / union) if union > 0 else 0.0


def smartdoc_worker(task):
    item, step, mode, weights = task
    perspective.set_geometry(**perspective.GEOM_SMALL_PAGE)
    perspective.EDGE.update(item.get("edge", {}))
    methods = SD_METHODS[:2] if mode == "base" else SD_METHODS
    gt = _sd_gt(item["gt"])
    cap = cv2.VideoCapture(item["video"])
    rows, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % step or i not in gt:
            continue
        base = dict(bg=item["bg"], doc=item["doc"], frame=i)
        if mode == "pool":
            scale, cands = perspective.pool_candidates(fr)
            rows.append(dict(base, cands=[dict(parts, err=perspective.corner_error(q / scale, gt[i], fr.shape),
                                               ji=sd_jaccard(q / scale, gt[i])) for q, parts in cands]))
            continue
        for name, kw in methods:
            t0 = time.perf_counter()
            quad, _ = perspective.detect(fr, weights=weights, **kw)
            dt = time.perf_counter() - t0
            row = dict(base, method=name, time=dt, detected=quad is not None, err=np.nan, ji=0.0)
            if quad is not None:
                row["err"] = perspective.corner_error(quad, gt[i], fr.shape)
                row["ji"] = sd_jaccard(quad, gt[i])
            rows.append(row)
    cap.release()
    return rows


def smartdoc_edge_tune(pool):
    """Edge front-end shared by all detectors, chosen for the two BASELINES on development videos."""
    items = [i for i in smartdoc_items() if i["split"] == "dev"]
    best, best_val = None, -1.0
    for pct, floor in itertools.product((75.0, 85.0, 91.0, 95.0, 97.5), (8.0, 16.0, 32.0)):
        cfg = dict(pct=pct, floor=floor)
        res = pool.map(smartdoc_worker, [(dict(i, edge=cfg), 12, "base", None) for i in items], chunksize=1)
        df = pd.DataFrame([r for rows in res for r in rows])
        ji = df.groupby("method")["ji"].mean()
        wrong = (df["detected"] & (df["ji"] < 0.5)).groupby(df["method"]).mean()
        val = float(ji.mean())
        print(f"pct {pct} floor {floor}: P1 JI {ji['P1 contour']:.3f} P2 JI {ji['P2 Hough']:.3f} "
              f"wrong {wrong['P1 contour']:.3f}/{wrong['P2 Hough']:.3f}", flush=True)
        if val > best_val:
            best_val, best = val, cfg
    print("edge front-end chosen on dev videos (mean JI of P1 and P2):", best, round(best_val, 4))
    update_params(edge=best)


def smartdoc_tune(pool):
    """Fusion weights and acceptance threshold from development videos (documents 001-002)."""
    items = [i for i in smartdoc_items() if i["split"] == "dev"]
    res = pool.map(smartdoc_worker, [(i, 12, "pool", None) for i in items], chunksize=1)
    frames = [r for rows in res for r in rows]
    n = len(frames)
    oracle = [max((c["ji"] for c in f["cands"]), default=0.0) for f in frames]
    print(f"dev frames {n}; candidates per frame {np.mean([len(f['cands']) for f in frames]):.1f}; "
          f"oracle mean JI {np.mean(oracle):.3f}; oracle JI>=0.9 {np.mean(np.array(oracle) >= 0.9):.3f}")
    arrs = [(np.array([[c["mean"], c["min"], c["area"], c["stab"]] for c in f["cands"]], np.float32).reshape(-1, 4),
             np.array([c["ji"] for c in f["cands"]], np.float32)) for f in frames]
    grid = [0.0, 0.1, 0.2, 0.35, 0.5]
    best, best_val = None, -1e9
    for wm, wn, wa, ws in itertools.product(grid, grid, [0.0, 0.1, 0.2, 0.35], grid):
        tot = wm + wn + wa + ws
        if tot <= 0:
            continue
        wv = np.float32([wm, wn, wa, ws]) / tot
        top = [(float((p @ wv).max()), float(j[int((p @ wv).argmax())])) if len(j) else (-1.0, 0.0) for p, j in arrs]
        sc, ji = np.array(top).T
        for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            acc = sc >= tau
            mean_ji = float((ji * acc).sum() / n)
            wrong = float((acc & (ji < 0.5)).sum() / n)
            val = mean_ji - 0.5 * wrong            # a wrong warp is worse than no warp
            if val > best_val:
                best_val, best = val, dict(w_mean=float(wv[0]), w_min=float(wv[1]), w_area=float(wv[2]),
                                           w_stab=float(wv[3]), tau=tau, dev_mean_ji=mean_ji, dev_wrong=wrong)
    print("fusion weights chosen on dev videos:", best)
    update_params(smartdoc=best, smartdoc_dev=dict(frames=n, oracle_ji=float(np.mean(oracle))))


def sd_weights(p):
    return {k: p["smartdoc"][k] for k in ("w_mean", "w_min", "w_area", "w_stab", "tau")}


def smartdoc_test(pool):
    p = load_params()
    items = [i for i in smartdoc_items() if i["split"] == "test"]
    res = pool.map(smartdoc_worker, [(i, 8, "detect", sd_weights(p)) for i in items], chunksize=1)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(RESULTS / "real_smartdoc_test.csv", index=False)
    df["found"] = df["err"] < 0.02
    df["ji90"] = df["ji"] >= 0.9
    df["wrong"] = df["detected"] & (df["ji"] < 0.5)
    df["none"] = ~df["detected"]
    agg = dict(ji=("ji", "mean"), ji90=("ji90", "mean"), found=("found", "mean"), wrong=("wrong", "mean"),
               none=("none", "mean"), time=("time", "mean"))
    out = dict(n_frames=int(len(df) // len(SD_METHODS)), n_videos=len(items),
               n_docs=int(df["doc"].nunique()))
    out["overall"] = df.groupby("method").agg(**agg).round(4).to_dict("index")
    out["mean_ji_by_background"] = df.pivot_table(index="method", columns="bg", values="ji").round(4).to_dict("index")
    out["ji90_by_background"] = df.pivot_table(index="method", columns="bg", values="ji90").round(4).to_dict("index")
    per_doc = df.pivot_table(index="doc", columns="method", values="ji")
    out["bootstrap_over_documents_mean_ji"] = {
        f"fusion minus {b}": paired_bootstrap(per_doc["Fusion (ours)"].values, per_doc[b].values)
        for b in ("P1 contour", "P2 Hough", "Fusion - min term", "Fusion - stability term", "Fusion - second view",
                  "Fusion - chroma view")}
    save_json(RESULTS / "real_smartdoc_test.json", out)
    print(json.dumps(out, indent=1))


# ============================================================================= SmartDoc-QA (end-to-end OCR)
SQ_OUT = (1654, 2339)              # A4 at 200 dpi, close to the native resolution of the page


def sdqa_items():
    """Unblurred photos of the 20 A4 documents (D21-30 are French shop receipts, not A4 pages)."""
    items = []
    for fn in sorted(os.listdir(REAL / "sdqa" / "img")):
        if fn.startswith("Orig"):
            continue
        ph, ms, dd, light, a, b = fn[:-4].split("_")
        doc = int(dd[1:])
        if doc > 20:
            continue
        items.append(dict(file=fn, phone=ph, series=ms, doc=doc, light=light, angle=f"{a}_{b}",
                          split="dev" if doc % 2 else "test"))
    return items


def sdqa_worker(task):
    item, specs, weights = task
    perspective.set_geometry(**perspective.GEOM_FULL_PAGE)     # the page fills most of each photo
    # the phone was held in landscape with the top of the page on the left
    img = cv2.rotate(imread(REAL / "sdqa" / "img" / item["file"]), cv2.ROTATE_90_CLOCKWISE)
    ref = normalize_text((REAL / "sdqa" / "gt" / f"page_{item['doc']}.txt").read_text(encoding="utf-8-sig"))
    # focus measure, independent of any processing: Laplacian variance of the central half of
    # the photo at a fixed size (some photos without a blur label are still out of focus)
    g = cv2.cvtColor(cv2.resize(img, (1800, 2400), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    item = dict(item, sharp=float(cv2.Laplacian(g[600:1800, 450:1350], cv2.CV_64F).var()))
    cache, rows = {}, []
    for spec in specs:
        mode = spec["rect"]
        if mode not in cache:
            t0 = time.perf_counter()
            if mode == "none":
                cache[mode] = (img, None, 0.0)
            else:
                quad, _ = perspective.detect(img, method=mode, weights=weights)
                rect = img if quad is None else perspective.warp_to_a4(img, quad, SQ_OUT)
                cache[mode] = (rect, quad is not None, time.perf_counter() - t0)
        rect, det, t_rect = cache[mode]
        t0 = time.perf_counter()
        out = apply_steps(rect, spec["steps"])
        dt = time.perf_counter() - t0
        rows.append(dict(item, method=spec["name"], cer=cer(ocr(to_u8(out)), ref), detected=det,
                         time=t_rect + dt))
    return rows


def _run_sdqa(items, specs, pool, weights):
    res = pool.map(sdqa_worker, [(i, specs, weights) for i in items], chunksize=1)
    return pd.DataFrame([r for rows in res for r in rows])


def sdqa_tune(pool):
    """Shadow-removal windows from development documents, by CER against the real transcripts."""
    p = load_params()
    items = [i for i in sdqa_items() if i["split"] == "dev" and
             (i["series"] == "S" or (i["light"] in ("L3", "L4") and i["angle"] in ("a0_b0", "a-10_b5")))]
    f = "fusion"
    specs = [dict(name="none", rect=f, steps=[])]
    specs += [dict(name=f"S1|w|{w}", rect=f, steps=[("shadow", dict(method="S1", w=w))]) for w in (15, 25, 41, 61, 91, 131)]
    specs += [dict(name=f"S1|a|{a}", rect=f, steps=[("shadow", dict(method="S1", w=SQ_FALLBACK[0], alpha=a, w_max=SQ_WMAX[0]))])
              for a in (1, 2, 3, 4, 6, 9)]
    specs += [dict(name=f"S2|w|{w}", rect=f, steps=[("shadow", dict(method="S2", w=w))]) for w in (16, 32, 64, 128, 256)]
    specs += [dict(name=f"S2|a|{a}", rect=f, steps=[("shadow", dict(method="S2", w=SQ_FALLBACK[1], alpha=a, w_max=SQ_WMAX[1]))])
              for a in (1, 2, 4, 6, 9, 14)]
    specs += [dict(name=f"sauvola|w|{w}", rect=f, steps=[("shadow", dict(method="sauvola", w=w))]) for w in (15, 25, 41, 61)]
    df = _run_sdqa(items, specs, pool, sd_weights(p))
    df.to_csv(RESULTS / "real_sdqa_dev.csv", index=False)
    tab = df.pivot_table(index="method", columns="light", values="cer")
    tab["all"] = df.groupby("method")["cer"].mean()
    print(tab.round(2).to_string())
    print("dev photos:", len(items), "page found by fusion:", float(df[df.method == "none"]["detected"].mean()))
    best = {}
    for key, pre in (("S1_w", "S1|w|"), ("S1_alpha", "S1|a|"), ("S2_w", "S2|w|"), ("S2_alpha", "S2|a|"),
                     ("sauvola_w", "sauvola|w|")):
        sub = tab.loc[[n for n in tab.index if n.startswith(pre)], "all"]
        best[key] = float(sub.idxmin().split("|")[-1])
    print("chosen on dev (by CER):", best)
    update_params(sdqa=best)


SQ_FALLBACK = (41, 64)
SQ_WMAX = (301, 600)


def sdqa_specs(p):
    k, L = p["sdqa"], p["lol"]
    s1 = ("shadow", dict(method="S1", w=int(k["S1_w"])))
    s1t = ("shadow", dict(method="S1", w=int(k["S1_w"]), alpha=k["S1_alpha"], w_max=SQ_WMAX[0]))
    s2 = ("shadow", dict(method="S2", w=int(k["S2_w"])))
    s2t = ("shadow", dict(method="S2", w=int(k["S2_w"]), alpha=k["S2_alpha"], w_max=SQ_WMAX[1]))
    sau = ("shadow", dict(method="sauvola", w=int(k["sauvola_w"])))
    ll = ("lowlight", dict(method="lime", gamma=L["gamma"], denoise="nlm", k_uniform=L["k_lime"]))
    llg = ("lowlight", dict(method="lime", gamma=L["gamma"], denoise="gain", k_weak=L["k_weak"],
                            k_strong=L["k_strong"], g0=L["g0"]))
    f = "fusion"
    return [dict(name="No processing", rect="none", steps=[]),
            dict(name="P1 rectify", rect="P1", steps=[]),
            dict(name="P2 rectify", rect="P2", steps=[]),
            dict(name="Fusion rectify", rect=f, steps=[]),
            dict(name="Shadow only (S1, no rectify)", rect="none", steps=[s1]),
            dict(name="Fusion + Sauvola", rect=f, steps=[sau]),
            dict(name="Fusion + S1", rect=f, steps=[s1]),
            dict(name="Fusion + S1 text-scale (ours)", rect=f, steps=[s1t]),
            dict(name="Fusion + S2", rect=f, steps=[s2]),
            dict(name="Fusion + S2 text-scale (ours)", rect=f, steps=[s2t]),
            dict(name="P1 + S1", rect="P1", steps=[s1]),
            dict(name="P2 + S1", rect="P2", steps=[s1]),
            dict(name="Fusion + LIME+NLM", rect=f, steps=[ll]),
            dict(name="Fusion + LIME+NLM > S1", rect=f, steps=[ll, s1]),
            dict(name="Fusion + S1 > LIME+NLM", rect=f, steps=[s1, ll]),
            dict(name="Fusion + gain-aware > S1 text-scale (all ours)", rect=f, steps=[llg, s1t])]


def sdqa_test(pool):
    p = load_params()
    items = [i for i in sdqa_items() if i["split"] == "test"]
    df = _run_sdqa(items, sdqa_specs(p), pool, sd_weights(p))
    df.to_csv(RESULTS / "real_sdqa_test.csv", index=False)
    df["tilted"] = np.where(df["angle"] == "a0_b0", "frontal", "tilted")
    df["group"] = np.where(df["doc"] <= 10, "modern", "old")
    out = dict(n_photos=len(items), n_docs=int(df["doc"].nunique()),
               photos_per_light=df[df.method == "No processing"].groupby("light").size().to_dict())
    order = [s["name"] for s in sdqa_specs(p)]
    tab = df.pivot_table(index="method", columns="light", values="cer").loc[order]
    tab["all"] = df.groupby("method")["cer"].mean()
    tab["median"] = df.groupby("method")["cer"].median()
    tab["time"] = df.groupby("method")["time"].mean()
    out["cer_by_light"] = tab.round(3).to_dict("index")
    out["cer_by_view"] = df.pivot_table(index="method", columns="tilted", values="cer").loc[order].round(3).to_dict("index")
    out["cer_by_group"] = df.pivot_table(index="method", columns="group", values="cer").loc[order].round(3).to_dict("index")
    out["cer_by_phone"] = df.pivot_table(index="method", columns="phone", values="cer").loc[order].round(3).to_dict("index")
    out["page_found_rate"] = df[df.method.isin(["P1 rectify", "P2 rectify", "Fusion rectify"])].groupby("method")[
        "detected"].mean().round(4).to_dict()
    pairs = [("No processing", "Fusion rectify"), ("P1 rectify", "Fusion rectify"), ("P2 rectify", "Fusion rectify"),
             ("Fusion rectify", "Fusion + S1"), ("Fusion + S1", "Fusion + S1 text-scale (ours)"),
             ("Fusion + S2", "Fusion + S2 text-scale (ours)"), ("Fusion + Sauvola", "Fusion + S1"),
             ("Fusion + S1", "Fusion + LIME+NLM > S1"), ("No processing", "Fusion + S1")]
    stats = {}
    for subset, d in (("all", df), ("shadow L3-L5", df[df.light.isin(["L3", "L4", "L5"])])):
        per_doc = d.pivot_table(index="doc", columns="method", values="cer")
        for a, b in pairs:
            stats[f"[{subset}] {a} minus {b}"] = paired_bootstrap(per_doc[a].values, per_doc[b].values)
    out["bootstrap_over_documents_cer"] = stats
    save_json(RESULTS / "real_sdqa_test.json", out)
    print(json.dumps(out, indent=1))


# ============================================================================= MIDV-2019 (real low light)
MIDV = REAL / "midv"
MIDV_DEV = ("02", "12", "16", "19", "23", "24", "30", "47")     # development documents; the rest are held out
MIDV_W = 1600                                                   # width of the rectified card
MIDV_TESS = "--oem 1 --psm 11 --dpi 150 -l eng"                 # sparse-text layout for identity cards


def midv_items(step=3):
    items = []
    for zp in sorted(MIDV.glob("*.zip")):
        for clip in ("DG", "DX", "LG", "LX"):
            for k in range(1, 31, step):
                items.append(dict(zip=os.path.relpath(zp), doc=zp.stem, clip=clip, frame=k,
                                  split="dev" if zp.stem in MIDV_DEV else "test",
                                  light="low" if clip[0] == "L" else "normal", phone=clip[1]))
    return items


def _midv_load(item):
    import zipfile
    with zipfile.ZipFile(item["zip"]) as z:
        names = z.namelist()
        stem = f"{item['clip']}{item['doc']}_{item['frame']:02d}"
        fr = cv2.imdecode(np.frombuffer(z.read(f"images/{item['clip']}/{stem}.tif"), np.uint8), cv2.IMREAD_COLOR)
        quad = np.float32(json.loads(z.read(f"ground_truth/{item['clip']}/{stem}.json"))["quad"])
        tj = [n for n in names if n.startswith("ground_truth/") and n.count("/") == 1 and n.endswith(".json")][0]
        tpl = json.loads(z.read(tj))
        ti = [n for n in names if n.startswith("images/") and n.count("/") == 1 and n.lower().endswith(".tif")][0]
        th, tw = cv2.imdecode(np.frombuffer(z.read(ti), np.uint8), cv2.IMREAD_GRAYSCALE).shape
    fields = []
    for f in tpl.values():
        v = f.get("value") if isinstance(f, dict) else None
        if not isinstance(v, str):
            continue
        v = normalize_text(v)
        if len(v) < 2 or not v.isascii() or not any(ch.isalnum() for ch in v):
            continue
        q = np.float32(f["quad"])
        x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        hgt = y1 - y0
        fields.append((v, (x0 - 0.6 * hgt, y0 - 0.4 * hgt, x1 + 0.6 * hgt, y1 + 0.4 * hgt)))
    return fr, quad, fields, (tw, th)


def orient_landscape(q):
    """Order a detected quadrilateral as TL, TR, BR, BL for a landscape card held roughly upright."""
    q = perspective.order_quad(q)
    best, best_y = None, 1e18
    for r in range(4):
        c = np.roll(q, -r, axis=0)
        top, side = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
        if top >= side and (c[0][1] + c[1][1]) / 2 < best_y:
            best, best_y = c, (c[0][1] + c[1][1]) / 2
    return q if best is None else best


def midv_field_cer(img_u8, fields, scale):
    """Character error over the template's text fields: words are assigned to a field by position."""
    import pytesseract
    from rapidfuzz.distance import Levenshtein
    d = pytesseract.image_to_data(img_u8, config=MIDV_TESS, output_type=pytesseract.Output.DICT)
    words = [(d["left"][i] + d["width"][i] / 2.0, d["top"][i] + d["height"][i] / 2.0, d["text"][i])
             for i in range(len(d["text"])) if d["text"][i].strip()]
    dist = n = 0
    for value, (x0, y0, x1, y1) in fields:
        ws = sorted((cx, t) for cx, cy, t in words
                    if x0 * scale <= cx <= x1 * scale and y0 * scale <= cy <= y1 * scale)
        hyp = normalize_text(" ".join(t for _, t in ws))
        dist += min(Levenshtein.distance(hyp, value), len(value))
        n += len(value)
    return 100.0 * dist / max(n, 1)


def midv_worker(task):
    item, specs, weights = task
    perspective.set_geometry(**perspective.GEOM_SMALL_PAGE)
    fr, gt, fields, (tw, th) = _midv_load(item)
    h, w = fr.shape[:2]
    inside = bool((gt[:, 0] >= 0).all() and (gt[:, 0] < w).all() and (gt[:, 1] >= 0).all() and (gt[:, 1] < h).all())
    base = dict(item, inside=inside, median_gray=float(np.median(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))))
    base.pop("zip")
    out_size = (MIDV_W, int(round(MIDV_W * th / tw)))
    scale = MIDV_W / float(tw)
    cache, rows = {}, []
    for spec in specs:
        key = (spec["rect"], spec.get("ablate"))
        if key not in cache:
            t0 = time.perf_counter()
            if spec["rect"] == "gt":
                quad, ji, err = gt, 1.0, 0.0
            else:
                quad, _ = perspective.detect(fr, method=spec["rect"], weights=weights, ablate=spec.get("ablate"))
                ji = 0.0 if quad is None else sd_jaccard(quad, gt, float(tw), float(th))
                err = np.nan if quad is None else perspective.corner_error(quad, gt, fr.shape)
                quad = None if quad is None else orient_landscape(quad)
            rect = None if quad is None else _warp_ordered(fr, quad, out_size)
            cache[key] = (rect, ji, err, time.perf_counter() - t0)
        rect, ji, err, t_det = cache[key]
        row = dict(base, method=spec["name"], detected=rect is not None, ji=ji, err=err, time=t_det)
        if spec.get("ocr", True):
            if rect is None:
                row["cer"] = 100.0              # a card that is not found cannot be read field by field
            else:
                t0 = time.perf_counter()
                out = to_gray01(rect) if spec["ll"] is None else lowlight.enhance(rect, **spec["ll"])[0]
                row["time"] = t_det + time.perf_counter() - t0
                row["cer"] = midv_field_cer(to_u8(out), fields, scale)
        rows.append(row)
    return rows


def _warp_ordered(img, quad, out_size):
    """Warp with a quadrilateral that is already ordered TL, TR, BR, BL."""
    w, h = out_size
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    m = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _run_midv(items, specs, pool, weights=None):
    res = pool.map(midv_worker, [(i, specs, weights) for i in items], chunksize=1)
    return pd.DataFrame([r for rows in res for r in rows])


def midv_tune(pool):
    """Low-light parameters from the low-light clips of the development documents, by field CER."""
    items = [i for i in midv_items() if i["split"] == "dev" and i["light"] == "low"]
    g = "gt"
    specs = [dict(name="none", rect=g, ll=None)]
    specs += [dict(name=f"clahe|{c}", rect=g, ll=dict(method="clahe", clip=c)) for c in (1.0, 2.0, 3.0, 4.0, 6.0)]
    specs += [dict(name=f"lime|{x}", rect=g, ll=dict(method="lime", gamma=x)) for x in (0.4, 0.6, 0.8, 1.0)]
    df = _run_midv(items, specs, pool)
    df = df[df.inside]
    tab = df.groupby("method")["cer"].mean()
    best = dict(clip=float(tab[[n for n in tab.index if n.startswith("clahe")]].idxmin().split("|")[1]),
                gamma=float(tab[[n for n in tab.index if n.startswith("lime")]].idxmin().split("|")[1]))
    cl, ga = dict(method="clahe", clip=best["clip"]), dict(method="lime", gamma=best["gamma"])
    ks = (0.5, 0.8, 1.2, 1.6, 2.0, 2.6, 3.2)
    specs = [dict(name=f"kclahe|{k}", rect=g, ll=dict(cl, denoise="nlm", k_uniform=k)) for k in ks]
    specs += [dict(name=f"klime|{k}", rect=g, ll=dict(ga, denoise="nlm", k_uniform=k)) for k in ks]
    specs += [dict(name=f"kpre|{k}", rect=g, ll=dict(ga, denoise="pre", k_uniform=k)) for k in ks]
    for kw_, ks_, g0 in itertools.product((0.5, 1.0, 1.6), (1.6, 2.4, 3.2, 4.0), (2.0, 4.0, 8.0)):
        if ks_ > kw_:
            specs.append(dict(name=f"gain|{kw_}|{ks_}|{g0}", rect=g,
                              ll=dict(ga, denoise="gain", k_weak=kw_, k_strong=ks_, g0=g0)))
    df2 = _run_midv(items, specs, pool)
    df2 = df2[df2.inside]
    tab2 = df2.groupby("method")["cer"].mean()
    for key, pre in (("k_clahe", "kclahe"), ("k_lime", "klime"), ("k_pre", "kpre")):
        best[key] = float(tab2[[n for n in tab2.index if n.startswith(pre + "|")]].idxmin().split("|")[1])
    gsel = tab2[[n for n in tab2.index if n.startswith("gain|")]].idxmin().split("|")
    best.update(k_weak=float(gsel[1]), k_strong=float(gsel[2]), g0=float(gsel[3]))
    pd.concat([df, df2]).to_csv(RESULTS / "real_midv_dev.csv", index=False)
    print(pd.concat([tab, tab2]).round(2).to_string())
    print("dev frames:", len(df[df.method == "none"]), "chosen on dev (by field CER):", best)
    update_params(midv=best)


def midv_specs(p):
    L = p["midv"]
    cl, ga = dict(method="clahe", clip=L["clip"]), dict(method="lime", gamma=L["gamma"])
    nlm_ = dict(ga, denoise="nlm", k_uniform=L["k_lime"])
    gain = dict(ga, denoise="gain", k_weak=L["k_weak"], k_strong=L["k_strong"], g0=L["g0"])
    specs = [dict(name="None", rect="gt", ll=None),
             dict(name="CLAHE", rect="gt", ll=dict(cl, denoise="none")),
             dict(name="LIME", rect="gt", ll=dict(ga, denoise="none")),
             dict(name="CLAHE + NLM", rect="gt", ll=dict(cl, denoise="nlm", k_uniform=L["k_clahe"])),
             dict(name="NLM before LIME", rect="gt", ll=dict(ga, denoise="pre", k_uniform=L["k_pre"])),
             dict(name="LIME + NLM", rect="gt", ll=nlm_),
             dict(name="LIME + gain-aware (ours)", rect="gt", ll=gain)]
    for m, lab in (("P1", "P1"), ("P2", "P2"), ("fusion", "Fusion")):
        specs.append(dict(name=f"{lab} detect, no enhancement", rect=m, ll=None))
        specs.append(dict(name=f"{lab} detect + LIME + NLM", rect=m, ll=nlm_))
    specs.append(dict(name="Fusion detect + gain-aware (all ours)", rect="fusion", ll=gain))
    for ab in ("mean", "min", "area", "stab", "views", "color"):
        specs.append(dict(name=f"Fusion - {ab}", rect="fusion", ablate=ab, ocr=False))
    return specs


def midv_test(pool):
    p = load_params()
    items = [i for i in midv_items() if i["split"] == "test"]
    df = _run_midv(items, midv_specs(p), pool, sd_weights(p))
    df.to_csv(RESULTS / "real_midv_test.csv", index=False)
    df = df[df.inside].copy()
    n_methods = df["method"].nunique()
    out = dict(n_frames=int(len(df) // n_methods), n_docs=int(df["doc"].nunique()),
               frames_per_light=df[df.method == "None"].groupby("light").size().to_dict(),
               median_gray=df[df.method == "None"].groupby("light")["median_gray"].median().round(1).to_dict())
    order = [s["name"] for s in midv_specs(p) if s.get("ocr", True)]
    tab = df[df.method.isin(order)].pivot_table(index="method", columns="light", values="cer").loc[order]
    tab["time"] = df.groupby("method")["time"].mean()
    out["field_cer_by_light"] = tab.round(3).to_dict("index")
    det = df[df.method.isin(["P1 detect, no enhancement", "P2 detect, no enhancement",
                             "Fusion detect, no enhancement"] + [f"Fusion - {a}" for a in ("mean", "min", "area", "stab", "views", "color")])].copy()
    det["found"] = det["err"] < 0.02
    det["ji90"] = det["ji"] >= 0.9
    det["wrong"] = det["detected"] & (det["ji"] < 0.5)
    out["detection"] = {light: d.groupby("method").agg(ji=("ji", "mean"), ji90=("ji90", "mean"), found=("found", "mean"),
                                                       wrong=("wrong", "mean")).round(4).to_dict("index")
                        for light, d in det.groupby("light")}
    stats = {}
    low = df[df.light == "low"]
    per_doc = low.pivot_table(index="doc", columns="method", values="cer")
    for a, b in (("None", "LIME + NLM"), ("LIME", "LIME + NLM"), ("LIME + NLM", "LIME + gain-aware (ours)"),
                 ("CLAHE + NLM", "LIME + NLM"), ("NLM before LIME", "LIME + NLM"),
                 ("P1 detect + LIME + NLM", "Fusion detect + LIME + NLM"),
                 ("P2 detect + LIME + NLM", "Fusion detect + LIME + NLM")):
        stats[f"[low light, CER] {a} minus {b}"] = paired_bootstrap(per_doc[a].values, per_doc[b].values)
    for light, d in det.groupby("light"):
        pj = d.pivot_table(index="doc", columns="method", values="ji")
        for b in ("P1 detect, no enhancement", "P2 detect, no enhancement", "Fusion - views", "Fusion - color"):
            stats[f"[{light}, JI] fusion minus {b}"] = paired_bootstrap(pj["Fusion detect, no enhancement"].values, pj[b].values)
    out["bootstrap_over_documents"] = stats
    save_json(RESULTS / "real_midv_test.json", out)
    print(json.dumps(out, indent=1))


STAGES = dict(kligler_tune=kligler_tune, kligler_test=kligler_test, lol_tune=lol_tune, lol_test=lol_test,
              smartdoc_edge_tune=smartdoc_edge_tune, smartdoc_tune=smartdoc_tune, smartdoc_test=smartdoc_test, sdqa_tune=sdqa_tune, sdqa_test=sdqa_test,
              midv_tune=midv_tune, midv_test=midv_test)

if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    with Pool(N_PROC) as pool:
        for name in sys.argv[1:]:
            print(f"===== {name}", flush=True)
            STAGES[name](pool)
