"""Write the development / held-out split of every real dataset to data/splits/<dataset>.csv.

The split is defined in dococr/real.py (always by document, never by photo); this script only lists it,
so the exact files behind every reported number can be checked without reading the code.

  python tools/list_splits.py        (needs the datasets in data/real, see tools/download_data.py)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dococr import real as R  # noqa: E402

OUT = ROOT / "data" / "splits"


def rel(v):
    """Paths inside the items become relative to data/real, with forward slashes."""
    if isinstance(v, str) and ("/" in v or "\\" in v):
        return Path(v).resolve().relative_to(R.REAL.resolve()).as_posix()
    return v


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, items in (("kligler", R.kligler_items()), ("lol", R.lol_items()), ("smartdoc", R.smartdoc_items()),
                        ("sdqa", R.sdqa_items()), ("midv", R.midv_items())):
        df = pd.DataFrame([{k: rel(v) for k, v in it.items()} for it in items])
        df.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
        print(f"{name:9s} {len(df):5d} items  " + "  ".join(f"{k} {v}" for k, v in df.split.value_counts().sort_index().items()))
