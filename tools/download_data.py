"""Download the public datasets and arrange them the way dococr/real.py expects.

  python tools/download_data.py                  all five datasets (about 36 GB on disk)
  python tools/download_data.py kligler lol      only the named ones
  python tools/download_data.py --dest D:/data   another target folder (default: data/real)

An archive that is already in place is not downloaded again, so the script can be rerun after an
interruption; a half-finished download is kept as "<name>.part" and restarted.
See data/README.md for the sources, their licences and the resulting layout.
"""
import io
import os
import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data" / "real"
UA = {"User-Agent": "dococr-data-fetch"}

KLIGLER_URL = "https://www.kaggle.com/api/v1/datasets/download/xuhangc/kliglers-dataset"
LOL_URL = "https://huggingface.co/datasets/okita-souji/LOLv1/resolve/main/{}.zip"
SMARTDOC_URL = "https://zenodo.org/api/records/1230218/files/testDataset.tar.gz/content"
SDQA_PARQUET_URL = "https://huggingface.co/datasets/34data/SmartDoc-QA/resolve/main/data.parquet"
SDQA_ZIP_URL = "https://zenodo.org/api/records/5293201/files/Dataset%20SmartDoc-QA.zip/content"
MIDV_URL = "ftp://smartengines.com/midv-500/extra/midv-2019/dataset/{}.zip"
MIDV_DOCS = ["02_aut_drvlic_new", "04_aut_id", "11_cze_passport", "12_deu_drvlic_new", "14_deu_id_new",
             "16_deu_passport_new", "19_esp_drvlic", "20_esp_id_new", "22_est_id", "23_fin_drvlic",
             "24_fin_id", "26_hrv_drvlic", "30_ita_drvlic", "35_nor_drvlic", "36_pol_drvlic", "42_svk_id",
             "47_usa_bordercrossing", "48_usa_passportcard", "49_usa_ssn82", "50_xpo_id"]


def fetch(url, dst):
    """Stream url to dst (via dst.part). Does nothing if dst exists."""
    dst = Path(dst)
    if dst.exists():
        print(f"  have {dst.name}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    print(f"  downloading {dst.name}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = shown = 0
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            if done - shown >= 256 << 20:
                shown = done
                print(f"    {done / 1e9:.1f} GB" + (f" of {total / 1e9:.1f}" if total else ""), flush=True)
    if total and done != total:
        raise IOError(f"{dst.name}: got {done} of {total} bytes")
    part.replace(dst)
    return dst


def kligler():
    """Kligler et al. shadow set: 300 shadowed photos (in/) and their shadow-free photos (gt/)."""
    d = REAL / "kligler"
    n = 0
    with zipfile.ZipFile(fetch(KLIGLER_URL, d / "k.zip")) as z:
        for name in z.namelist():
            m = re.match(r"Kligler/(?:train|test)/(input|target)/([^/]+)$", name)
            if m:
                out = d / ("in" if m.group(1) == "input" else "gt") / m.group(2)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
                n += 1
    print(f"  kligler: {n} images")


def lol():
    """LOL v1: test pairs in low/ and high/, training pairs in train_low/ and train_high/."""
    d = REAL / "lol"
    n = 0
    for part, prefix in (("test", ""), ("train", "train_")):
        with zipfile.ZipFile(fetch(LOL_URL.format(part), d / f"{part}.zip")) as z:
            for name in z.namelist():
                m = re.match(rf"{part}/(low|high)/(\d+\.png)$", name)
                if m:
                    out = d / (prefix + m.group(1)) / m.group(2)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(z.read(name))
                    n += 1
    print(f"  lol: {n} images")


def smartdoc():
    """SmartDoc 2015 Challenge 1 test set: videos and ground truth as test/<background>_<document>.<ext>."""
    d = REAL / "smartdoc1"
    out_dir = d / "test"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(fetch(SMARTDOC_URL, d / "testDataset.tar.gz"), "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.replace("\\", "/").split("/")
            if os.path.splitext(parts[-1])[1].lower() not in (".avi", ".xml"):
                continue
            bg = [p for p in parts if p.lower().startswith("background")]
            src = tf.extractfile(m)
            with open(out_dir / ((bg[0] + "_" if bg else "") + parts[-1]), "wb") as o:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    o.write(block)
            n += 1
    print(f"  smartdoc1: {n} files")


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file through HTTP range requests."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, buf):
        if len(buf) == 0 or self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        req = urllib.request.Request(self.url, headers=dict(UA, Range=f"bytes={self.pos}-{end}"))
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def sdqa_transcripts(d):
    """The 30 ground-truth transcripts, read out of the 13 GB Zenodo archive without downloading it."""
    gt = d / "gt"
    gt.mkdir(parents=True, exist_ok=True)
    if len(list(gt.glob("page_*.txt"))) == 30:
        print("  have the 30 transcripts")
        return
    n = 0
    with zipfile.ZipFile(io.BufferedReader(HttpFile(SDQA_ZIP_URL), buffer_size=4 << 20)) as z:
        for info in z.infolist():
            if "/Ground_truth/page_" in info.filename and info.filename.endswith(".txt"):
                (gt / os.path.basename(info.filename)).write_bytes(z.read(info))
                n += 1
    print(f"  sdqa: {n} transcripts")


def sdqa():
    """SmartDoc-QA: the photos without added blur (img/) and the page transcripts (gt/)."""
    import pyarrow.parquet as pq

    d = REAL / "sdqa"
    sdqa_transcripts(d)
    img = d / "img"
    img.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(fetch(SDQA_PARQUET_URL, d / "data.parquet"))
    n = 0
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["filename", "image"])
        for fn, im in zip(t.column("filename").to_pylist(), t.column("image").to_pylist()):
            if "_Ob" in fn or "_Mb" in fn:          # synthetic out-of-focus and motion blur: not used
                continue
            (img / fn).write_bytes(im)
            n += 1
    print(f"  sdqa: {n} photos")


def midv():
    """MIDV-2019: one archive per document type, read in place by dococr/real.py."""
    d = REAL / "midv"
    for doc in MIDV_DOCS:
        fetch(MIDV_URL.format(doc), d / f"{doc[:2]}.zip")
    print(f"  midv: {len(list(d.glob('*.zip')))} archives")


SETS = dict(kligler=kligler, lol=lol, smartdoc=smartdoc, sdqa=sdqa, midv=midv)

if __name__ == "__main__":
    args = sys.argv[1:]
    if "--dest" in args:
        i = args.index("--dest")
        REAL = Path(args[i + 1]).resolve()
        del args[i:i + 2]
    unknown = [a for a in args if a not in SETS]
    if unknown:
        sys.exit(f"unknown dataset {unknown}; choose from {list(SETS)}")
    for name in args or list(SETS):
        print(f"== {name} -> {REAL / ('smartdoc1' if name == 'smartdoc' else name)}", flush=True)
        SETS[name]()
