"""Word count and speaking time of the speaker notes (130 words per minute)."""
import json, re, sys
from pathlib import Path
root = Path(__file__).resolve().parent.parent / "deck" / "project"
order = ["cover", "objective", "dataset", "shadow", "perspective", "lowlight", "combined", "conclusion"]
tot = 0
by = {}
for s in order:
    h = (root / "slides" / f"{s}.html").read_text(encoding="utf-8")
    note = re.search(r"<aside>(.*?)</aside>", h, re.S).group(1)
    head = re.match(r"\[(.*?)\]", note).group(1)
    n = len(re.sub(r"^\[.*?\]", "", note).split())
    who = head.split(",")[-1].strip()
    by[who] = by.get(who, 0) + n
    tot += n
    print(f"{s:12s} {head:24s} {n:4d} words  {n / 130 * 60:5.1f} s at 130 wpm")
print("total", tot, "words = %.2f min at 130 wpm, %.2f min at 140 wpm" % (tot / 130, tot / 140), by)
