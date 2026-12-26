# Project status

## v0.5.0 — Defect classification

Added HOG, local binary pattern, contrast, and shape features from image pixels and predicted regions. Compared logistic regression, random forest, and SVM. Serialized the validation winner as a trusted local model.

17 pytest tests passed. Random forest had 0.981 validation macro F1 and 0.962 held-out test macro F1. Scratch recall was 0.808. Metrics are for normal synthetic captures and include per-class scores, confusion matrices, and timings.

## Next milestone

v0.6.0 adds configurable inspection decisions.

## Previous milestones

See [CHANGELOG.md](CHANGELOG.md) for milestone history.
