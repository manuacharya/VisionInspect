# Project status

## v0.9.0 — Reporting, integration, and CI

Added PDF quality reports with persisted outcomes, severity totals, actual observations, and inspection images. Added filtered dashboard export, a repeatable integration demo, and a GitHub Actions workflow.

23 pytest tests passed with Ruff lint, formatting, pip check, and actionlint. Headless Chrome verified all four pages, uploads, human review, CSV downloads, and the PDF download. A fresh 1,200-image demo trained all three classifiers, produced PASS, FAIL, and REVIEW_REQUIRED, and recorded a review. The exported report reconciled to two final passes and one failure.

## Next milestone

v1.0.0 covers formal benchmarking and release. Work stopped after v0.9.0.

## Previous milestones

See [CHANGELOG.md](CHANGELOG.md) for milestone history.
