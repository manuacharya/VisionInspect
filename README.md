# VisionInspect

*See Defects. Ensure Quality.*

VisionInspect is a local, CPU-only visual inspection system for simulated machined metal plates.
It detects and localizes scratches, cracks, pits, contamination, and discoloration. It records
PASS, FAIL, or REVIEW_REQUIRED with reasons and gives reviewers an auditable way to resolve
uncertain inspections.

![VisionInspect quality overview from an actual local run](docs/screenshots/quality-overview.png)

[Image inspection](docs/screenshots/image-inspection.png) ·
[Batch inspection](docs/screenshots/batch-inspection.png) ·
[Inspection history and review](docs/screenshots/inspection-history.png) ·
[Originals, ground-truth masks, predicted masks, and annotations](docs/inspection-examples.png)

## Run locally

Use Python 3.12. The application runs without a GPU or cloud services.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,inspection]'
visioninspect-generate
python -m visioninspect.classification --metrics models/evaluation.json
streamlit run src/visioninspect/dashboard.py
```

Reuse `data/synthetic` if the default dataset has already been generated. The dashboard includes
three example plates, accepts PNG, JPEG, or WebP uploads up to 12 MiB each, and processes batches of
up to 12 images and 48 MiB in total. The classifier defaults to `models/champion.joblib` and history to
`data/inspections.sqlite3`. Set `VISIONINSPECT_MODEL` and `VISIONINSPECT_DATABASE` to select other local
paths. Load model artifacts from trusted locations.

To generate a fresh dataset, train the classifiers, inspect three plates, record a simulated review,
and export a CSV and PDF in one run, use a new output directory:

```bash
python -m visioninspect.demo --output reports/demo
```

## Architecture

```mermaid
flowchart TD
    Input["Encoded product image"] --> Prepare["Validate, decode, and preprocess"]
    Prepare --> Gate{"Capture quality"}
    Gate -->|Unsuitable| Review["REVIEW_REQUIRED"]
    Gate -->|Acceptable| Detect["Residual luminance and chroma detection"]
    Detect --> Localize["Mask, contours, boxes, and measurements"]
    Localize --> Predict["Extract features and predict category"]
    Predict --> Decide["Assess severity and apply decision rules"]
    Decide --> History["SQLite inspection history"]
    Review --> History
    History --> UI["Streamlit dashboard and quality analytics"]
    History --> Reports["CSV and PDF exports"]
    UI --> Human["Operator review"]
    Human --> History
```

**Stack** Python 3.12, OpenCV Headless, NumPy, and Pillow for image processing, scikit-image and
scikit-learn for features and classification, SQLite for persistence, Pandas and Plotly for
analytics, Streamlit for the dashboard, ReportLab for PDF, and pytest, Ruff, and GitHub Actions
for verification.

## Dataset and vision pipeline

The seed-42 dataset contains 1,200 color images at 256 × 256 pixels. The renderer builds 200 base
surfaces with brushed texture, lighting variation, noise, and blur. Each base surface produces one
variant in each of six classes, including a clean plate. One capture per base surface is
intentionally blurred or underexposed. All variants of each base surface stay in the same split.

| Split | Base surfaces | Images |
| --- | ---: | ---: |
| Training | 140 | 840 |
| Validation | 30 | 180 |
| Test | 30 | 180 |

The generator writes color PNGs, binary PNG masks, and a CSV manifest with image ID, base
surface ID, split, category, capture condition, severity, defect area, and an inclusive-top-left,
exclusive-bottom-right bounding box. Clean images have zero mask area. The mask describes the
simulated footprint before global blur. [Dataset statistics](docs/dataset-statistics.json) ·
[Renderer examples](docs/dataset-examples.png)

The application preserves the decoded original, resizes with the aspect ratio intact, and
generates a lighting-normalized CLAHE view. The detector uses smoothed grayscale residuals and
RGB chroma deviations. Morphological closing and minimum-area filtering retain connected regions.
Predicted regions provide area, length, perimeter, and shape. HOG, local binary patterns, color
contrast, and shape features feed the trained classifier. Model selection compared logistic
regression, random forest, and SVM on validation macro F1. The chosen model was then measured on
held-out captures. Inference consumes encoded image pixels only.

## Inspection decisions

- **PASS** requires acceptable capture quality, no localized anomaly, and a sufficiently clear
  clean-class prediction.
- **FAIL** requires a localized anomaly and a clear non-clean category that reaches an area,
  length, or region-count limit. The defaults are 0.9% affected area, a 50-pixel length limit
  or 32 pixels for cracks, and a four-region limit.
- **REVIEW_REQUIRED** covers poor captures, low classifier margin, and ambiguous or small
  localized anomalies. An operator can submit a final PASS or FAIL. SQLite retains the initial
  decision and all review actions.

Size measurements refer to pixels in the resized image. The classifier margin is an uncalibrated
decision score. Final pass, failure, and pending-review rates use all selected inspections as their
denominator. First-pass yield uses initial passes over the same total. Defect frequencies count
inspections by predicted class. Repeat evaluations are retained and identified by a fingerprint.

## Verified results

On 150 normal held-out synthetic captures, the random forest reached 0.962 macro F1 and the
detector reached 0.929 pixel IoU. Mean single-image latency was 58.46 ms, and batch processing
with SQLite persistence reached 10.08 images/s. The decision rules agreed with the synthetic
reference on 72.0% of normal captures and 52.7% with unseen texture. All 30 intentionally
poor captures went to review.

See the [benchmark report](benchmarks/README.md) and [raw measurements](benchmarks/results.json)
for accuracy by capture condition and defect size, timing, memory, and model size. Earlier
milestone data remains available for the [detector comparison](docs/detector-validation.json),
[segmentation](docs/segmentation-test.json), and
[classifier evaluation](docs/classifier-evaluation.json).

```bash
python -m pip check
ruff check .
ruff format --check .
pytest -q
```

## Limitations

The dataset and decision rubric are simulated. Performance on production cameras, parts, lighting,
and defect populations requires separate data and validation. The pipeline assumes a consistent
machined plate and can miss faint scratches and small defects, or mistake new surface textures
for anomalies. Blur and exposure checks operate on the same resized capture used for detection.
Metrics reflect this CPU, software environment, synthetic generator, and the selected thresholds.
VisionInspect is a portfolio and educational application for simulated inspection.

[Release notes](docs/release-v1.0.0.md) · [Résumé and interview notes](docs/portfolio.md) ·
[Changelog](CHANGELOG.md)
