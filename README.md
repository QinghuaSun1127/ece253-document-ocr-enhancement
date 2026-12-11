# Document Image Enhancement for Smartphone OCR

Shadow removal, perspective rectification and low-light enhancement for phone photos of documents.

Final project of ECE 253, Fundamentals of Digital Image Processing (UC San Diego, Fall 2026).
Team: Qinghua Sun (shadow removal), Ziteng Wang (perspective rectification), Wenqi Ye (low-light enhancement).

A phone photo of a page is often tilted, partly shadowed, or dark and noisy, and each of these raises the
character error rate (CER) of OCR. This project builds a classical pipeline that finds the page, warps it
flat and enhances it before a fixed Tesseract OCR, and measures what each step is worth on real phone
photos. For every artifact we compare two baseline methods and one adaptation of our own.

```
photo -> page detection (P1 / P2 / fusion) -> warp to A4 -> low-light step (CLAHE / LIME, + NLM)
      -> shadow step (S1 / S2 / Sauvola) -> Tesseract 5 -> CER against the true text
```

## Main results (held-out documents)

| Artifact | Data | Baselines | Ours | Verdict |
|---|---|---|---|---|
| Shadow | SmartDoc-QA, 260 real shadow photos, CER | no shadow step 48.4%, S1 closing 5.7%, S2 percentile 5.6% | text-scale window: 5.9% (S1), 5.4% (S2) | no gain: difference from fixed S1 is -0.2 points, 95% CI -1.0 to 0.3 |
| Perspective | SmartDoc 2015, 1,902 frames, mean Jaccard index | P1 contour 0.788, P2 Hough 0.534 | candidate fusion: 0.883 | helps: +0.095 over P1, 95% CI 0.074 to 0.119 |
| Low light | LOL, 115 pairs, SSIM | CLAHE + NLM 0.845, LIME + NLM 0.877 | gain-aware NLM: 0.880 | negligible: +0.003 at three times the runtime |
| Combined | SmartDoc-QA, 400 photos with tilt and shadow, CER | no processing 31.7%, P1 + S1 21.4%, P2 + S1 9.1% | fusion + S1: 5.8% | recommended pipeline: fusion, LIME + NLM, S1 gives 5.7% |

Two limits are part of the results. On real low-light identity cards (MIDV-2019) the best method only
lowers the field CER from 79.4% to 72.6%, while the same cards read at 38% in normal light. And on one
SmartDoc background (desk 5: the page lies on other white sheets, under a cable and pens) every detector
fails; fusion reaches a Jaccard index of 0.07 there.

The final report is `report/report.pdf`. The slides, the speaker script and two backup slides (fusion ablation,
evaluation protocol) are in `docs/`.

## Methods

* **Shadow.** Estimate the paper background B, then divide: J = c * I / max(B, eps). S1 estimates B with a
  grayscale closing, S2 with the 90th percentile in tiles. Comparator: Sauvola binarization. Our adaptation
  sets the window from the measured text height h: w = alpha * h.
* **Perspective.** P1 takes the largest convex quadrilateral among the Canny contours. P2 builds one from
  Hough lines. Our fusion pools the candidates of both, computed on three views of the image (gray,
  contrast-normalized gray, chroma), and scores each by the mean and the minimum edge support of its sides
  and by the plausibility of its area.
* **Low light.** CLAHE (L1) and LIME (L2), each followed by Non-Local Means. Our adaptation makes the NLM
  strength grow with the local gain of the enhancement.

## Repository layout

| Path | Content |
|---|---|
| `dococr/shadow.py`, `perspective.py`, `lowlight.py` | the methods |
| `dococr/pipeline.py`, `common.py` | combined pipeline, OCR wrapper, CER, bootstrap |
| `dococr/real.py` | tuning and held-out evaluation on the five real datasets |
| `dococr/synth.py`, `experiments.py` | simulated capture set and its experiments |
| `dococr/real_slides.py`, `real_figures.py`, `figures.py` | figures |
| `tools/download_data.py` | downloads and arranges the public datasets |
| `tools/list_splits.py` | writes the development / held-out lists to `data/splits/` |
| `tools/verify_slides.py` | checks every number on the slides against the result files |
| `tools/exp_views.py` | development-set experiment behind the chroma view |
| `data/README.md` | dataset sources, layout and splits |
| `results/` | held-out results (JSON, CSV), chosen parameters, run logs, figures |
| `deck/project/` | slide sources (HTML, CSS) |
| `docs/` | slides and speaker script |
| `report/` | final report (`report.pdf`), its LaTeX source, and the scripts that write its tables and charts and check its numbers |

## Setup

Python 3.12 and Tesseract 5.4 (English model). On Windows the code looks for Tesseract in
`C:\Program Files\Tesseract-OCR`; elsewhere it must be on the `PATH`.

```
pip install -r requirements.txt
python tools/download_data.py
```

The download is about 36 GB; `data/README.md` lists the sources and how to fetch a single dataset.

## Reproducing the results

Run from the repository root. Each `*_tune` stage chooses parameters on the development part and writes
them to `results/params_real.json`; each `*_test` stage evaluates on the held-out part and writes
`results/real_<dataset>_test.json` and `.csv`.

```
python -m dococr.real kligler_tune kligler_test lol_tune lol_test
python -m dococr.real smartdoc_edge_tune smartdoc_tune smartdoc_test
python -m dococr.real sdqa_tune sdqa_test midv_tune midv_test
```

The simulated set (only used for the case with all three artifacts in one photo):

```
python -m dococr.synth
python -m dococr.experiments tune_shadow tune_edge tune_persp tune_lowlight tune_combined test
```

Figures and checks:

```
python -m dococr.real_slides
python tools/verify_slides.py
```

The evaluation uses 20 worker processes (`N_PROC` in `dococr/real.py`); lower it on a smaller machine.
The committed `results/` are the output of these commands; `results/logs/` also keeps the logs of earlier
runs, and the latest run of each stage is the one reported. Runtimes in the tables depend on the machine.

## Evaluation protocol

* Every dataset is split by document. All parameters are chosen on the development part only.
* OCR is fixed for all methods: Tesseract 5 LSTM, `--oem 1 --psm 3`. CER = edit distance / length of the
  true text, after collapsing whitespace.
* Page detection is scored with the Jaccard index in the page plane, as in the SmartDoc competition.
* PSNR and SSIM are computed after a global affine intensity fit to the reference.
* Confidence intervals are paired bootstraps over documents, 10,000 resamples.
* The page detector was revised twice (edge thresholds, chroma view) after failures were seen on held-out
  videos. Each revision was designed and tuned on development videos only.
* No public dataset has all three artifacts in one photo. That case is covered by the simulated set only:
  CER 65.8% with no processing, 4.8% with the full pipeline, and 22.2% when shadow removal runs before
  the low-light step.

## References

1. N. Kligler, S. Katz, A. Tal, "Document enhancement using visibility detection," CVPR 2018.
2. C. Wei, W. Wang, W. Yang, J. Liu, "Deep Retinex decomposition for low-light enhancement," BMVC 2018.
3. J.-C. Burie et al., "ICDAR 2015 competition on smartphone document capture and OCR (SmartDoc)," ICDAR 2015.
4. N. Nayef et al., "SmartDoc-QA: a dataset for quality assessment of smartphone captured document images,
   single and multiple distortions," ICDAR 2015.
5. K. Bulatov et al., "MIDV-2019: challenges of the modern mobile-based document OCR," ICMV 2019.
6. X. Guo, Y. Li, H. Ling, "LIME: low-light image enhancement via illumination map estimation," IEEE TIP, 2017.
7. A. Buades, B. Coll, J.-M. Morel, "A non-local algorithm for image denoising," CVPR 2005.
8. J. Sauvola, M. Pietikainen, "Adaptive document image binarization," Pattern Recognition, 2000.
