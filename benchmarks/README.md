# VisionInspect v1.0.0 benchmark

## Reproduce the run

From the repository root, install `.[dev,inspection]` with Python 3.12 and run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/run.py \
  --output benchmarks/reproduced-results.json
```

The command generates a fresh seed-42 dataset in a temporary directory, retrains all three
classifiers, selects the winner by validation macro F1, then scores the frozen pipeline. It uses
the v0.9.0 detector, capture-quality gate, and decision configuration throughout. Detector inputs
come from image pixels. Manifest annotations and masks supply the scoring references.

To regenerate the tracked visual sample, add `--examples docs/inspection-examples.png`. The
six displayed cases are the first normal validation capture per class in manifest order.

## Test cohorts and scoring

| Cohort | Construction |
| --- | --- |
| Raw test | All 180 original test images, each from one of 30 base surfaces withheld from train and validation. |
| Normal | The 150 original test images labeled as normal captures. |
| Noise and lighting | The same 150 normal test captures with seeded achromatic Gaussian noise (8 gray-level standard deviation) and a left-to-right brightness ramp of ±24 levels. |
| Unseen texture | The same 150 normal test captures overlaid with diagonal cross-hatching absent from training. The two waves have amplitudes 7 and 5 and coordinate periods 15 and 21 pixels, with phases fixed per held-out base surface. |
| Poor quality | Original test captures intentionally blurred or underexposed by the renderer. |
| Defect size | Normal defective captures with 1–149, 150–599, or at least 600 annotated pixels. |

The stress variants are paired with the normal test images and retain the same reference masks
and labels. The normal and stress cohorts overlap. The size bins exclude clean images.

- Classification accuracy is the fraction of images with the correct category. Macro F1 averages
  over reference classes present in each cohort. Standalone classification and segmentation
  evaluate every image, including those stopped by the deployed quality gate.
- Pixel micro metrics pool true positives, false positives, and false negatives. Per-image IoU
  and Dice assign one to paired empty masks. Pixel precision or recall with a zero denominator is
  undefined. Detection recall divides defective images with at least one overlapping predicted
  pixel by all defective images in the cohort.
- The independent synthetic decision reference sends intentionally poor captures to review, passes
  clean normal captures, sends minor defects to review, and fails moderate and severe defects.
  The stress cohorts retain their normal-capture reference because perturbations preserve the
  part condition. Decision accuracy compares initial outcomes with this rubric. Review rate
  counts automated REVIEW_REQUIRED decisions across the entire cohort. Clean false rejection
  counts automated FAIL outcomes divided by all clean images in the cohort, with clean review
  reported separately.
- Warm single-image timings start with PNG bytes in memory and include decoding, analysis,
  annotation, and the initial outcome. They exclude disk reads, database writes, and rendering.
  Batch throughput uses the real batch inspection path for the 150 normal test images, split into
  batches of at most 12, with SQLite writes included and image reads outside timing.
- Model fit durations time each estimator's fit. Workflow duration also includes feature
  extraction, evaluation, selection, and serialization. RSS is the Linux high-water mark of the
  benchmark process through batch processing, including imports and training. RAM, timing, and
  throughput describe this run and can vary with system load.

## Measured results

Linux Mint 22.3, Python 3.12.3, Intel Core i7-3537U, two cores and four logical
threads, approximately 8 GB RAM. OpenCV and numerical libraries used one thread.
The dataset contains 200 images per class, with 1,000 normal captures, 97 blurred,
and 103 underexposed. The original held-out set contains 150 normal captures,
14 blurred captures, and 16 underexposed captures.

| Timing or size | Result |
| --- | ---: |
| Dataset generation, 1,200 PNG and mask pairs | 33.98 s |
| Dataset files, including masks and metadata | 89.05 MB |
| Classifier workflow, including feature extraction and evaluation | 52.86 s |
| Random forest fit | 0.913 s |
| Compressed random forest artifact | 209,880 bytes |
| Normal inspection latency, mean / P50 / P95 | 58.46 / 57.78 / 64.78 ms |
| All original test captures, mean / P50 / P95 | 51.60 / 57.28 / 64.68 ms |
| Batch throughput with SQLite persistence, 150 images in 13 batches | 10.08 images/s |
| Peak benchmark process RSS | 235.88 MiB |

| Model | Fit time (s) | Validation macro F1 |
| --- | ---: | ---: |
| Logistic regression | 0.188 | 0.9554 |
| Random forest | 0.913 | 0.9810 |
| Support vector machine | 0.099 | 0.9736 |

| Test cohort | Images | Class accuracy | Macro F1 | Pixel IoU / Dice | Overlap recall | Decision accuracy | Review rate | Clean false rejection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All original captures | 180 | 92.2% | 0.924 | 0.900 / 0.947 | 91.3% | 76.7% | 40.0% | 0/30 |
| Normal | 150 | 96.7% | 0.962 | 0.929 / 0.963 | 96.2% | 72.0% | 28.0% | 0/18 |
| Noise and lighting | 150 | 84.0% | 0.824 | 0.770 / 0.870 | 98.5% | 72.7% | 34.0% | 2/18 |
| Unseen texture | 150 | 75.3% | 0.700 | 0.383 / 0.554 | 100.0% | 52.7% | 36.0% | 3/18 |
| Poor quality | 30 | 70.0% | 0.674 | 0.733 / 0.846 | 55.6% | 100.0% | 100.0% | 0/12 |
| Blurred | 14 | 78.6% | 0.817 | 0.740 / 0.851 | 75.0% | 100.0% | 100.0% | 0/6 |
| Underexposed | 16 | 62.5% | 0.417 | 0.731 / 0.845 | 40.0% | 100.0% | 100.0% | 0/6 |

| Normal defective capture size | Images | Class accuracy | Macro F1 | Pixel IoU / Dice | Overlap recall | Decision accuracy | Review rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–149 pixels | 38 | 86.8% | 0.872 | 0.809 / 0.895 | 86.8% | 36.8% | 60.5% |
| 150–599 pixels | 39 | 100.0% | 1.000 | 0.920 / 0.959 | 100.0% | 71.8% | 46.2% |
| At least 600 pixels | 55 | 100.0% | 1.000 | 0.933 / 0.965 | 100.0% | 89.1% | 0.0% |

The classifier recognized 21 of 26 normal scratches (80.8% recall). The poor-capture gate sent
all 30 deliberately blurred or underexposed images to manual review. Among clean images, review
rose from 1/18 in the normal cohort to 7/18 with noise and lighting and 13/18 with unseen
texture. The unseen-texture predictions overlapped every reference defect while the pixel IoU
fell to 0.383. The overlap metric credits any intersection and the IoU reflects the additional
predicted area.

[Machine-readable results](results.json) include the class support, decision confusion matrices
in PASS, FAIL, REVIEW_REQUIRED order, threshold configuration, and latency distributions by cohort.
