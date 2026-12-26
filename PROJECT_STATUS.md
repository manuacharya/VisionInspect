# Project status

## v1.0.0 — Benchmarking and release

VisionInspect is complete for simulated visual inspection. The repository includes the
end-to-end inspection app, SQLite history, review controls, report exports, automated
verification, benchmark measurements, release notes, and portfolio material.

The release benchmark regenerated 1,200 images on the target CPU, retrained all three
classifiers, and checked normal, noisy and lighting-shifted, unseen-texture, poor-quality,
and defect-size cohorts. On 150 normal held-out captures, macro F1 was 0.962 and pixel
IoU was 0.929. Unseen-texture IoU was 0.383. Batch throughput including SQLite writes
was 10.08 images/s.

Verification passed 23 pytest tests, Ruff lint and formatting, `pip check`, and
`actionlint` on the local machine. Headless Chrome captured all four dashboard pages and
verified uploads, inspections, human review, and CSV/PDF downloads.

[Benchmark report](benchmarks/README.md) · [Raw measurements](benchmarks/results.json) ·
[Release notes](docs/release-v1.0.0.md) · [Changelog](CHANGELOG.md)
