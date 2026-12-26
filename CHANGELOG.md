# Changelog

## v1.0.0

- Added reproducible CPU benchmarks across original, stressed, and defect-size cohorts.
- Recorded latency, batch throughput, memory, artifact size, and classification, segmentation,
  detection, and decision performance.
- Captured all four dashboard pages with browser automation and added sample originals,
  ground-truth and predicted masks, and localized results.
- Completed the architecture and methodology documentation, release notes, and portfolio material.

## v0.9.0

- Added PDF quality reports with persisted outcomes, severity totals, actual observations, and inspection images. Added filtered dashboard export, a repeatable integration demo, and a GitHub Actions workflow.

## v0.8.0

- Added quality overview, single-image inspection, bounded batch processing, and history and review pages. Added representative samples, Plotly charts, decision filters, and CSV downloads.

## v0.7.0

- Added transactional SQLite inspection history, image fingerprints, localized defects, repeat inspection history, append-only manual review, UTC date and batch filters, and reconciled quality indicators.

## v0.6.0

- Added PASS, FAIL, and REVIEW_REQUIRED decisions with capture quality stops, classifier margins, and configurable severity limits based on affected area, region length, and region count. Measurements use processed-image pixels.

## v0.5.0

- Added HOG, local binary pattern, contrast, and shape features from image pixels and predicted regions. Compared logistic regression, random forest, and SVM. Serialized the validation winner as a trusted local model.

## v0.4.0

- Added connected regions, bounded boxes, contour overlays, areas, lengths, affected fractions, and a four-panel inspection example. Defined empty-mask scoring and evaluated the locked detector on the held-out test split.

## v0.3.0

- Compared three configurations on 150 normal validation captures. Selected the residual luminance and chroma detector with connected-component filtering by balanced accuracy. Thresholds and minimum region size are configurable.

## v0.2.0

- Added bounded PNG, JPEG, and WebP decoding, original RGB preservation, aspect-ratio resizing, smoothing, illumination normalization, CLAHE, and configurable capture quality checks. The assessment exposes review reasons for the decision engine.

## v0.1.0

- Added the Python 3.12 project and the synthetic dataset generation command.
- Added clean metal surfaces and five defect categories with segmentation masks,
  bounding boxes, severity labels, and simulated capture quality labels.
- Added train, validation, and test splits grouped by base surface.
- Added dataset manifests, summary statistics, example images, and generation tests.
