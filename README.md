# VisionInspect

*See Defects. Ensure Quality.*

VisionInspect is a CPU-friendly visual quality inspection application for simulated machined
metal plates. It locates and classifies visible defects and records PASS, FAIL, or
REVIEW_REQUIRED decisions in a local inspection history.

## Generate the dataset

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,inspection]'
visioninspect-generate
python -m visioninspect.classification --metrics models/evaluation.json
streamlit run src/visioninspect/dashboard.py
```

The dashboard includes sample plates, single-image and batch inspections, outcome
analytics, and a human review queue. The classifier defaults to
`models/champion.joblib` and the database to `data/inspections.sqlite3`. Set
`VISIONINSPECT_MODEL` or `VISIONINSPECT_DATABASE` to use another local path.
Choose trusted model artifacts when configuring a model path.

```bash
ruff check .
ruff format --check .
pytest
```

The default run writes 1,200 pairs of 256 × 256 PNG images and masks to
`data/synthetic`. For a smaller run, use
`visioninspect-generate --output data/smoke --base-surfaces 6`.
Use a fresh output directory for each run. The same seed, settings, and software
environment reproduce the same image and mask bytes, manifest, statistics, and preview.
Use `--seed` to select a different dataset.

## Dataset layout

| File or directory | Contents |
| --- | --- |
| `images/` | Color PNGs and the only inputs intended for inference |
| `masks/` | Grayscale PNGs with 255 on the simulated defect and 0 elsewhere |
| `manifest.csv` | Image and base-surface IDs, relative paths, split, class, severity, quality, box coordinates, and defect area in pixels |
| `statistics.json` | Generation settings, split sizes, class counts, severity counts, and quality counts |
| `examples.png` | Representative images and their ground-truth masks |

Each base surface produces six images, one per category. The generator assigns
the base surfaces to approximately 70% training, 15% validation, and 15% test before
rendering the images. Every variation of a base surface stays in its assigned split.
Each surface has one simulated low-quality image, with the category selected
independently for each surface. Normal-quality images also vary in lighting, noise,
and blur.

Bounding boxes use pixel coordinates with an inclusive top-left and exclusive
bottom-right corner. Clean images have empty box fields, zero defect area, and
severity `none`. For defective images, `minor`, `moderate`, and `severe` reflect
the simulated defect scale within each category. Low-quality annotations describe
capture conditions. Masks mark the simulated defect footprint before global blur,
and the manifest and masks are ground truth for training and evaluation.

![Synthetic machined metal samples with their ground-truth masks](docs/dataset-examples.png)

The default seed produces 840 training, 180 validation, and 180 test images.
See the [default dataset statistics](docs/dataset-statistics.json) for the full breakdown.

The renderer approximates surface texture and common visual defects under controlled
conditions. Synthetic evaluation measures performance on this simulation. Real-world
use would require representative production images and independent validation. The
project is a simulation for portfolio and educational use.

## Inspection and quality metrics

PNG, JPEG, and WebP uploads must be 12 MiB or smaller, with side lengths between
64 and 2,048 pixels. VisionInspect checks exposure, clipping, and sharpness,
then applies residual luminance and color detection. The classifier uses
gradients, texture, color contrast, and shape features from predicted regions.
Poor captures require review before classification. A clear defect can fail on
affected area, region count, or length. Length is measured in pixels after resizing.

Pass, failure, and pending-review rates divide the latest recorded outcome
counts by all inspections in the selected scope. First-pass yield divides initial
passes by that same total. A human review preserves the original decision and
updates the final outcome. Average processing time covers image preparation
through the automated decision. Defect frequency counts inspections by predicted
defect class. Multiple inspections of the same file each contribute to the totals.

See the [detector comparison](docs/detector-validation.json),
[segmentation results](docs/segmentation-test.json), and
[classifier evaluation](docs/classifier-evaluation.json) for measured results.

## Run the complete demo

```bash
python -m visioninspect.demo --output reports/demo
```

Use a new output directory. The demo regenerates the default synthetic dataset,
trains all three classifiers, inspects three representative images, and records one
simulated human review. It stores the model, evaluation metrics, inspection
database, CSV, and PDF report under the requested directory. The dashboard also
exports the filtered history as CSV and PDF.
