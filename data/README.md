# Data

All experiments use photos taken with real phones, from five public datasets. The datasets are not stored
in this repository (about 36 GB on disk, and each has its own terms of use). `tools/download_data.py`
downloads them from the sources below and arranges them under `data/real/` the way the code expects.

```
python tools/download_data.py              # everything
python tools/download_data.py kligler lol  # or only some of: kligler lol smartdoc sdqa midv
```

## Sources

| Folder | Dataset | Used for | Downloaded from | Size |
|---|---|---|---|---|
| `real/kligler/` | Kligler, Katz, Tal: document shadow set (CVPR 2018) | shadow removal, SSIM / PSNR | Kaggle mirror `xuhangc/kliglers-dataset` | 0.5 GB |
| `real/lol/` | LOL v1, Wei et al. (BMVC 2018) | low-light enhancement, SSIM / PSNR | Hugging Face mirror `okita-souji/LOLv1` | 0.7 GB |
| `real/smartdoc1/` | SmartDoc 2015, Challenge 1 (ICDAR 2015) | page detection, Jaccard index | Zenodo record 1230218 (`testDataset.tar.gz`), CC BY 4.0 | 3.1 GB |
| `real/sdqa/` | SmartDoc-QA, Nayef et al. (ICDAR 2015) | shadow removal and end-to-end OCR | photos: Hugging Face mirror `34data/SmartDoc-QA`; transcripts: Zenodo record 5293201, CC BY 4.0 | 17.8 GB |
| `real/midv/` | MIDV-2019, Bulatov et al. (ICMV 2019) | low-light OCR and detection | `ftp://smartengines.com/midv-500/extra/midv-2019/dataset/` (20 of the 50 document types) | 15.8 GB |

Kligler, LOL and the SmartDoc-QA photos come from third-party mirrors of the authors' releases. Check the
terms of each dataset before using it for anything other than research.

## Layout after download

```
data/real/kligler/in/<doc>_<nn>.jpg          shadowed photo        gt/<doc>_<nn>.jpg   shadow-free photo
data/real/lol/low/<n>.png, high/<n>.png      15 official test pairs
data/real/lol/train_low/, train_high/        485 training pairs
data/real/smartdoc1/test/<background>_<document>.avi and .gt.xml   (150 videos, corner ground truth)
data/real/sdqa/img/<phone>_<series>_D<doc>_<light>_a<..>_b<..>.jpg (1,210 photos without added blur)
data/real/sdqa/gt/page_<doc>.txt             transcripts
data/real/midv/<nn>.zip                      one archive per document type, read in place
```

## Development and held-out parts

Every dataset is split by document, never by photo, so no document appears on both sides. Parameters are
chosen on the development part only. The rule for each dataset is in `dococr/real.py`; the resulting
lists are in `data/splits/*.csv` (written by `tools/list_splits.py`).

| Dataset | Rule | Development | Held out |
|---|---|---|---|
| Kligler | documents sorted by name, every second one | 13 documents | 12 documents, 156 photos |
| LOL | training pairs 1 to 60 for tuning | 60 pairs | training pairs 61 to 160 and the 15 test pairs: 115 pairs |
| SmartDoc 2015 | document numbers 001 and 002 of each type | 60 videos | numbers 003 to 005: 90 videos, 1,902 frames (every 8th) |
| SmartDoc-QA | the 20 A4 documents, odd numbers | 10 documents | even numbers: 10 documents, 400 photos |
| MIDV-2019 | 8 named document types (`MIDV_DEV`) | 8 documents | 12 documents, 465 frames |

## Simulated set

No public dataset has shadow, tilt and low light in the same photo, so that single case uses a simulated
capture set: 24 rendered A4 pages, 12 photos each, with a projective camera, shadow masks and
Poisson-Gaussian sensor noise. It is generated, with fixed seeds, by

```
python -m dococr.synth
```

from the three public-domain texts in `data/text/` (Project Gutenberg). The page renderer uses the fonts
in `C:\Windows\Fonts`, so the set regenerates identically only on Windows.
