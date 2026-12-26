# Project status

## v0.4.0 — Segmentation and localization

Added connected regions, bounded boxes, contour overlays, areas, lengths, affected fractions, and a four-panel inspection example. Defined empty-mask scoring and evaluated the locked detector on the held-out test split.

16 pytest tests passed. Across all 180 test captures, pixel micro IoU was 0.900, Dice 0.947, precision 0.940, and recall 0.955. No predicted regions on 30 clean captures. See docs/segmentation-test.json.

## Next milestone

v0.5.0 trains and compares defect classifiers.

## Previous milestones

See [CHANGELOG.md](CHANGELOG.md) for milestone history.
