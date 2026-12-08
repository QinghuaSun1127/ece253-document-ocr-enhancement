# Speaker script: Document Image Enhancement for Smartphone OCR

ECE 253 final presentation, 8 minutes. Time marks are the target for each slide.

## Slide 1. Document Image Enhancement for Smartphone OCR

**0:00–0:20, Wenqi** (38 words)

Good evening. We are Qinghua, Ziteng and Wenqi. Our project improves OCR on phone photos of documents. Each of us owns one artifact: shadows, perspective, and low light. Every result you will see comes from real phone photos.

## Slide 2. Reliable OCR from a phone photo of a document

**0:20–1:05, Wenqi** (91 words)

The system takes a phone photo, finds the page, warps it flat, then enhances it before a fixed Tesseract OCR. We study three artifacts. Shadows lower local contrast. An oblique view shrinks and shears the text. Low light makes the photo dark and noisy. For each one we compare two baseline methods and one adaptation of our own. The main metric is character error rate against the true text. For page detection we use the Jaccard index between the detected and the true page. We also report PSNR, SSIM and runtime.

## Slide 3. Five public sets of real phone photos

**1:05–1:55, Qinghua** (95 words)

All of our data are real phone photos from five public datasets. SmartDoc 2015 gives video frames of pages on five desks, with true page corners. SmartDoc-QA gives pages under five lighting conditions, including real cast shadows, from two phones, with the full transcript. Kligler pairs each shadowed page with a shadow-free photo. LOL pairs real low-light photos with normal-light ones. MIDV-2019 has hand-held identity cards filmed in very low light. We split every set by document. All parameters were chosen on the development part, and every number that follows is from the held-out part.

## Slide 4. Real shadows: 48.4% → 5.7% CER

**1:55–3:05, Qinghua** (146 words)

A shadow is a local drop in light. Tesseract binarizes with one global threshold, so the shaded part of the page is lost. On the 260 real shadow photos of SmartDoc-QA, the error after rectification alone is 48 percent. Our two baselines estimate the paper background and divide it out. S1 uses a grayscale closing, S2 uses the 90th percentile in tiles. Both bring the error down to about 6 percent, the same level as photos with even light. Our adaptation sets the window from the measured text height. It did not help: the difference from fixed S1 is 0.2 points in the wrong direction, inside the confidence interval, and on the Kligler set its SSIM is slightly lower. So our first hypothesis is not supported. The practical choice is plain S1: the same accuracy as S2 at a third of a second instead of three.

## Slide 5. Fusion finds more pages, with fewer wrong warps

**3:05–4:20, Ziteng** (160 words)

Rectification needs the four page corners. P1 takes the largest quadrilateral among the Canny contours. P2 builds one from Hough lines. Each fails in its own way, so our method pools the candidates of both, computed on three views of the image: gray, contrast-normalized gray, and chroma. It scores every candidate by how well edges support its sides and whether its area is plausible. On 1,900 held-out SmartDoc frames, fusion reaches a mean Jaccard index of 0.88, against 0.79 for P1 and 0.53 for P2, with the fewest wrong quadrilaterals. Both differences are significant. The lower table shows where the gain comes from: on desk four, a white page on a light desk, the chroma view lifts the score from 0.62 to 0.97. In real low light, fusion matches the better baseline. The choice carries through to OCR: with the same shadow step, P1 gives 21 percent error and fusion 6. The limit is desk five, where every method fails.

## Slide 6. Denoising restores the image; OCR barely recovers

**4:20–5:35, Wenqi** (146 words)

In low light the camera raises its gain, so the photo is dark and noisy. CLAHE and LIME both brighten the image, but they amplify the noise as well: on the LOL pairs, SSIM after LIME alone is lower than with no processing. Adding Non-Local Means after brightening raises SSIM from 0.63 to 0.88. Our adaptation denoises more strongly where the gain is larger. It adds 0.003 to SSIM: statistically significant, but too small to matter, at three times the runtime. For OCR we used MIDV-2019, identity cards filmed in very low light. The best method lowers the field error only from 79 to 73 percent, while the same cards in normal light read at 38. Most of the text is lost at capture. Our earlier simulation went from 100 percent to 4, so simulated noise was far too optimistic. That is why real data mattered.

## Slide 7. Tilt and shadow together: 31.7% → 5.8% CER

**5:35–6:50, Ziteng** (153 words)

Now the artifacts together. SmartDoc-QA photos are tilted, and most are under a real shadow. With no processing the error is 32 percent. Rectification alone does not help, because the shadow remains: 34 percent. Shadow removal alone does not help either, because the page is still tilted: 34 percent. Together they give 5.8 percent, and the median photo is at 1.1 percent. The page detector matters all the way to the text. With the same shadow step, P1 ends at 21 percent, P2 at 9, and fusion at 5.8. Adding the low-light step to these normally lit photos changes nothing, so the full pipeline can always stay on. No public dataset has all three artifacts in one photo. For that case we only have our simulated captures: the error goes from 66 percent to under 5, and the order matters. Low light must come before shadow removal; the reverse order gives 22 percent.

## Slide 8. One of three adaptations earned its place

**6:50–8:00, Qinghua** (144 words)

To conclude. We proposed three document-specific adaptations and tested each against its baselines on held-out real photos. One of the three earned its place. Candidate fusion finds more pages, makes fewer wrong warps, and that gain reaches the final text. The text-scale shadow window gave no gain, and the gain-aware denoiser a negligible one. We report both as negative results. The pipeline we recommend is fusion detection, then LIME with Non-Local Means, then closing-based shadow removal. On real tilted and shadowed photos it lowers the error from 32 percent to under 6, in under a second per photo. The second lesson is about data. Our simulation said low-light OCR was solved; real dark frames showed it is not. The limits: cluttered backgrounds still defeat every detector, and no public set has all three artifacts at once. Thank you. We are happy to take questions.

## Slide 9. What each part of the fusion contributes

**Backup, for questions** (74 words)

This is the ablation of our fusion detector on held-out SmartDoc frames. The extra views contribute most: the chroma view alone adds 0.07 to the mean Jaccard index, because a white page on a tinted desk has little gray contrast. Removing the minimum-side-support term returns more pages but doubles the wrong ones, which is why the tuning kept it. The stability term received zero weight. Desk five remains a failure case for every method.

## Slide 10. How the numbers were obtained

**Backup, for questions** (51 words)

Every dataset is split by document, so no document appears on both sides. Parameters were chosen on the development part only. Confidence intervals come from a paired bootstrap over documents. We revised the page detector twice after seeing failures on held-out videos; both revisions were designed and tuned on development videos.

## Timing

Slides 1 to 8: 973 words, about 7.5 minutes at 130 words per minute.
Words per speaker: Wenqi 275, Qinghua 385, Ziteng 313.
