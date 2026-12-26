# VisionInspect v1.0.0

VisionInspect v1.0.0 completes the local visual inspection workflow for simulated machined
plates, from image validation and defect localization to operator review and quality reports.

## Included in this release

- Seeded synthetic generation for 1,200 annotated images, with train, validation, and test groups
  assigned by base surface.
- Image quality checks, classical segmentation, and a lightweight random-forest classifier from
  a three-model validation comparison.
- Configurable inspection decisions and SQLite history with repeat-image identification and
  append-only review records.
- Four Streamlit pages for quality overview, single and batch inspection, and history and review.
  CSV and PDF exports use the stored inspection records.
- Reproducible CPU benchmarks with separately reported capture stress tests and pixel-area bins.
  Actual dashboard screenshots and examples with originals, reference masks, predicted masks,
  and localization are included.

## Verification and scope

See the [benchmark report](../benchmarks/README.md) for measured performance, the
[raw results](../benchmarks/results.json) for the configuration and cohort counts, and the
[README](../README.md) for setup and limitations. The release uses synthetic data and is intended
for portfolio and educational use.

All 23 pytest tests passed locally, along with Ruff lint and formatting, `pip check`, and
`actionlint`. Headless Chrome verified the four pages, the automated inspection outcomes,
saved human review, and CSV and PDF downloads.

To update a local checkout, reinstall the pinned dependencies and
retrain the classifier with the documented command. Keep the SQLite database and the local
datasets under `data/` if you want to retain past inspections and images.

To recapture the four dashboard screenshots on a machine with local Chrome, install the
optional capture dependency and run the automated screen capture after training the model:

```bash
python -m pip install -e '.[capture]'
python scripts/capture_dashboard.py
```

The script uses an isolated database, uploads the checked-in sample PNGs, verifies decision and
review flows, and writes screenshots under `docs/screenshots/`.
