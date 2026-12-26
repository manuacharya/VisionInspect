# Project status

## v0.3.0 — Classical defect detection

Compared three configurations on 150 normal validation captures. Selected the residual luminance and chroma detector with connected-component filtering by balanced accuracy. Thresholds and minimum region size are configurable.

14 pytest tests passed. Selected detector achieved 98.75% balanced accuracy, 97.5% defect recall, and 100% specificity on the synthetic validation subset. See docs/detector-validation.json.

## Next milestone

v0.4.0 measures segmentation and localizes predicted defects.

## Previous milestones

See [CHANGELOG.md](CHANGELOG.md) for milestone history.
