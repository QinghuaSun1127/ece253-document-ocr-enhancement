"""Simulated capture set that mirrors the proposal's capture protocol.

24 A4 pages with known transcripts x 12 photos per page:
  9 well-lit: angles {0, 25, 45} deg x {no, soft, hard} shadow
  2 low-light front-facing (~20 lux, ~5 lux), same pose as the well-lit 0 deg photo
  1 combined: 25 deg + hard shadow + ~20 lux, same pose as the well-lit 25 deg photo
Pages 0-11 are development pages, 12-23 are held-out test pages.

This is a SIMULATION (rendered pages, projective camera, shadow masks, Poisson-Gaussian sensor
noise). It stands in for the real phone captures until those are available.

Usage:  python -m dococr.synth
"""
import json
import re
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .common import DATA, imwrite

PAGE_W, PAGE_H = 1654, 2339          # A4 at 200 dpi
CANVAS_W, CANVAS_H = 1800, 2400      # simulated photo size
N_PAGES = 24
FONT_DIR = Path(r"C:\Windows\Fonts")
FONTS = ["arial.ttf", "times.ttf", "calibri.ttf", "georgia.ttf", "verdana.ttf", "tahoma.ttf",
         "cambria.ttc", "segoeui.ttf", "consola.ttf", "trebuc.ttf", "pala.ttf", "cour.ttf"]
SIZES = [30, 36, 44, 27, 33, 40, 48, 29, 38, 31, 42, 34]
BOOKS = {"pride": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
         "frankenstein": "https://www.gutenberg.org/cache/epub/84/pg84.txt",
         "sherlock": "https://www.gutenberg.org/cache/epub/1661/pg1661.txt"}

CONDITIONS = [(f"a{a:02d}_{s}", a, s, "well") for a in (0, 25, 45) for s in ("none", "soft", "hard")]
CONDITIONS += [("a00_lux20", 0, "none", "lux20"), ("a00_lux05", 0, "none", "lux05"),
               ("a25_hard_lux20", 25, "hard", "lux20")]


# ----------------------------------------------------------------------------- text
def _clean(text):
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", " - "),
                 ("\u2013", "-"), ("_", ""), ("\u00e9", "e"), ("\u00e8", "e"), ("\u00e6", "ae"),
                 ("\u00a3", ""), ("\u00bd", ""), ("\u2026", "...")):
        text = text.replace(a, b)
    return text.encode("ascii", "ignore").decode("ascii")


def load_paragraphs():
    """Public-domain prose (Project Gutenberg), cached in data/text."""
    tdir = DATA / "text"
    tdir.mkdir(parents=True, exist_ok=True)
    paras = []
    for name, url in BOOKS.items():
        f = tdir / f"{name}.txt"
        if not f.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        raw = f.read_text(encoding="utf-8", errors="ignore")
        m1 = re.search(r"\*\*\* START OF.*?\*\*\*", raw)
        m2 = re.search(r"\*\*\* END OF", raw)
        body = _clean(raw[m1.end() if m1 else 0: m2.start() if m2 else len(raw)])
        body = body[len(body) // 10:]          # skip front matter
        for p in re.split(r"\n\s*\n", body):
            p = re.sub(r"\s+", " ", p).strip()
            if 250 <= len(p) <= 900 and "[" not in p and "CHAPTER" not in p.upper():
                paras.append(p)
    return paras


# ----------------------------------------------------------------------------- page rendering
def _font(name, size):
    path = FONT_DIR / name
    if not path.exists():
        path = FONT_DIR / "arial.ttf"
    return ImageFont.truetype(str(path), size)


def _wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def render_page(k, paras):
    """Render page k. Returns (gray uint8 page, transcript)."""
    rng = np.random.default_rng(1000 + k)
    font_name = FONTS[(k * 5 + k // 12) % len(FONTS)]
    size = SIZES[(k * 7 + 3) % len(SIZES)]
    font = _font(font_name, size)
    head_font = _font(font_name, int(size * 1.7))
    spacing = float(rng.choice([1.2, 1.3, 1.45]))
    margin = int(rng.integers(130, 190))
    img = Image.new("L", (PAGE_W, PAGE_H), 255)
    d = ImageDraw.Draw(img)
    transcript = []
    y = margin
    heading = f"Report {k + 1}: Notes and Observations"
    d.text((margin, y), heading, font=head_font, fill=15)
    transcript.append(heading)
    y += int(size * 1.7 * 1.6)
    max_w = PAGE_W - 2 * margin
    line_h = int(size * spacing)
    start = int(rng.integers(0, len(paras) - 40))
    pi = 0
    has_table = (k % 4 == 3)
    while True:
        if has_table and pi == 1:                      # simple ruled table after the first paragraph
            rows, cols = 4, 3
            cell_h = int(size * 2.0)
            if y + rows * cell_h + line_h * 4 < PAGE_H - margin:
                cw = max_w // cols
                words = ["North", "South", "East", "West", "Total", "Mean", "Rate", "Unit", "Zone"]
                for r in range(rows + 1):
                    d.line([(margin, y + r * cell_h), (margin + cols * cw, y + r * cell_h)], fill=40, width=3)
                for c in range(cols + 1):
                    d.line([(margin + c * cw, y), (margin + c * cw, y + rows * cell_h)], fill=40, width=3)
                for r in range(rows):
                    for c in range(cols):
                        cell = (f"{words[int(rng.integers(len(words)))]} {int(rng.integers(10, 99))}"
                                if c == 0 else f"{rng.uniform(1, 900):.1f}")
                        d.text((margin + c * cw + int(size * 0.5), y + r * cell_h + int(size * 0.45)),
                               cell, font=font, fill=15)
                        transcript.append(cell)
                y += rows * cell_h + line_h
        lines = _wrap(d, paras[start + pi], font, max_w)
        if y + len(lines) * line_h > PAGE_H - margin:
            fit = (PAGE_H - margin - y) // line_h
            if fit < 3:
                break
            lines = lines[:fit]
        for ln in lines:
            d.text((margin, y), ln, font=font, fill=15)
            transcript.append(ln)
            y += line_h
        y += int(line_h * 0.6)
        pi += 1
        if y > PAGE_H - margin - 3 * line_h:
            break
    return np.array(img), " ".join(transcript), dict(font=font_name, size=size, table=has_table)


# ----------------------------------------------------------------------------- camera
def page_homography(k, angle_deg):
    """Projective camera looking at the page centre, tilted by angle_deg. Deterministic per (page, angle)."""
    rng = np.random.default_rng(5000 + 97 * k + int(angle_deg))
    th = -np.deg2rad(angle_deg)                       # top edge moves away from the camera
    yaw = np.deg2rad(rng.uniform(-5, 5))
    roll = np.deg2rad(rng.uniform(-4, 4))
    rx = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    rot = rz @ rx @ ry
    dist = 400.0
    f = 0.74 * CANVAS_H * dist / 297.0
    cx = CANVAS_W / 2 + rng.uniform(-40, 40)
    cy = CANVAS_H / 2 + rng.uniform(-40, 40)
    world = np.array([[-105, -148.5, 0], [105, -148.5, 0], [105, 148.5, 0], [-105, 148.5, 0]], float)
    cam = world @ rot.T + np.array([0, 0, dist])
    px = np.stack([f * cam[:, 0] / cam[:, 2] + cx, f * cam[:, 1] / cam[:, 2] + cy], axis=1)
    src = np.float32([[0, 0], [PAGE_W - 1, 0], [PAGE_W - 1, PAGE_H - 1], [0, PAGE_H - 1]])
    return cv2.getPerspectiveTransform(src, px.astype(np.float32)), px


def desk_background(k):
    """Wood-like desk: horizontal grain plus low-frequency variation (linear reflectance, RGB)."""
    rng = np.random.default_rng(7000 + k)
    grain = rng.normal(0, 1, (CANVAS_H, 1)).astype(np.float32)
    grain = cv2.blur(grain, (1, 7))
    grain = np.repeat(grain, CANVAS_W, axis=1)
    low = cv2.resize(rng.normal(0, 1, (12, 9)).astype(np.float32), (CANVAS_W, CANVAS_H),
                     interpolation=cv2.INTER_CUBIC)
    tex = 1.0 + 0.10 * grain / (grain.std() + 1e-6) + 0.08 * low
    base = np.array([0.20, 0.30, 0.42], np.float32) * float(rng.uniform(0.7, 1.15))   # BGR
    desk = tex[..., None] * base[None, None, :]
    if k % 3 == 0:        # a light notebook partly in view: a competing rectangle
        x0 = int(rng.integers(-200, 80))
        y0 = int(rng.integers(CANVAS_H - 420, CANVAS_H - 250))
        cv2.rectangle(desk, (x0, y0), (x0 + 620, y0 + 700), (0.62, 0.66, 0.70), -1)
    if k % 3 == 1:        # a dark cable/pen crossing a corner
        p0 = (int(rng.integers(0, 300)), 0)
        p1 = (CANVAS_W, int(rng.integers(200, 600)))
        cv2.line(desk, p0, p1, (0.05, 0.05, 0.06), 14)
    return np.clip(desk, 0.02, 1.0)


def shadow_mask(k, angle, kind, quad):
    """Occluder shadow: a half-plane plus an arm/phone-like bar, covering part of the page."""
    rng = np.random.default_rng(9000 + 31 * k + angle)
    c = quad.mean(axis=0)
    ext = quad.max(axis=0) - quad.min(axis=0)
    phi = rng.uniform(0, 2 * np.pi)
    n = np.array([np.cos(phi), np.sin(phi)])
    p0 = c + n * rng.uniform(-0.10, 0.22) * ext.mean()
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    mask = (((xx - p0[0]) * n[0] + (yy - p0[1]) * n[1]) > 0).astype(np.float32)
    bar = np.zeros((CANVAS_H, CANVAS_W), np.float32)
    t = np.array([-n[1], n[0]])
    b0 = p0 + t * rng.uniform(-0.3, 0.3) * ext.mean()
    b1 = b0 - n * rng.uniform(0.25, 0.45) * ext.mean()
    cv2.line(bar, tuple(int(v) for v in b0), tuple(int(v) for v in b1), 1.0, int(rng.uniform(90, 170)))
    mask = np.maximum(mask, bar)
    sigma = 2.5 if kind == "hard" else float(rng.uniform(40, 65))
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def simulate_photo(k, page_gray, angle, shadow, light):
    """Return (BGR uint8 photo, page corners in the photo)."""
    cond_id = ["none", "soft", "hard"].index(shadow) * 3 + ["well", "lux20", "lux05"].index(light)
    rng = np.random.default_rng(11000 + 131 * k + 7 * angle + 1009 * cond_id)
    hmat, quad = page_homography(k, angle)
    paper = page_gray.astype(np.float32) / 255.0
    paper = 0.04 + 0.86 * paper                                    # ink 0.04, paper 0.90 reflectance
    paper += rng.normal(0, 0.006, paper.shape).astype(np.float32)   # paper fibre texture
    paper = cv2.GaussianBlur(paper, (0, 0), 0.8)
    warped = cv2.warpPerspective(paper, hmat, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.ones_like(paper), hmat, (CANVAS_W, CANVAS_H), flags=cv2.INTER_LINEAR)
    desk = desk_background(k)
    # a thin contact shadow around the page edge
    edge_sh = cv2.GaussianBlur(alpha, (0, 0), 6)
    desk = desk * (1 - 0.35 * np.clip(edge_sh - alpha, 0, 1))[..., None]
    refl = warped[..., None] * alpha[..., None] + desk * (1 - alpha[..., None])
    # illumination: lamp falloff, then the occluder shadow (slightly bluish ambient)
    yy, xx = np.mgrid[0:CANVAS_H, 0:CANVAS_W].astype(np.float32)
    d = rng.uniform(0, 2 * np.pi)
    ramp = ((xx - CANVAS_W / 2) * np.cos(d) + (yy - CANVAS_H / 2) * np.sin(d)) / CANVAS_H
    illum = (0.90 + 0.12 * ramp)[..., None] * np.ones(3, np.float32)
    if shadow != "none":
        m = shadow_mask(k, angle, shadow, quad)[..., None]
        att = (np.array([0.40, 0.36, 0.33], np.float32) if shadow == "hard"
               else np.array([0.62, 0.58, 0.55], np.float32))
        illum = illum * (1 - m * (1 - att))
    lin = np.clip(refl, 0, 1) ** 2.2 * illum
    # sensor: Poisson shot noise + Gaussian read noise in electrons, then display gain
    electrons_white, white_out, read = {"well": (4000.0, 0.85, 2.0), "lux20": (28.0, 0.22, 3.0),
                                        "lux05": (7.0, 0.09, 3.0)}[light]
    e = rng.poisson(np.clip(lin * electrons_white, 0, None)).astype(np.float32)
    e += rng.normal(0, read, e.shape).astype(np.float32)
    out = np.clip(e / electrons_white * white_out, 0, 1) ** (1 / 2.2)
    out = cv2.GaussianBlur(out, (0, 0), 0.6)                         # demosaic/lens softness
    img = np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)
    return img, quad


# ----------------------------------------------------------------------------- driver
def _make_page(args):
    k, paras = args
    split = "dev" if k < N_PAGES // 2 else "test"
    out = DATA / "sim" / split
    page, transcript, meta = render_page(k, paras)
    imwrite(out / "pages" / f"p{k:02d}.png", page)
    entries = []
    for name, angle, shadow, light in CONDITIONS:
        img, quad = simulate_photo(k, page, angle, shadow, light)
        fname = f"p{k:02d}_{name}.jpg"
        imwrite(out / fname, img, quality=93)
        entries.append(dict(file=fname, page=k, cond=name, angle=angle, shadow=shadow, light=light,
                            corners=quad.round(2).tolist(), ref=f"p{k:02d}_a{angle:02d}_none.jpg",
                            transcript=transcript, **meta))
    return split, entries


def main():
    paras = load_paragraphs()
    print(f"{len(paras)} paragraphs available")
    with Pool(12) as pool:
        res = pool.map(_make_page, [(k, paras) for k in range(N_PAGES)])
    for split in ("dev", "test"):
        entries = [e for s, es in res if s == split for e in es]
        (DATA / "sim" / split).mkdir(parents=True, exist_ok=True)
        with open(DATA / "sim" / split / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=1)
        print(split, len(entries), "photos")


if __name__ == "__main__":
    main()
