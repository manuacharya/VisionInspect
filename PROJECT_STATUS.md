# Project status

## v0.1.0 — Foundation and dataset generation

The generator creates 256 × 256 color images of machined metal plates, ground-truth
binary masks, bounding boxes, synthetic severity labels, and capture quality
labels. All six variants of the same base surface share one split.

Generate the default dataset with `visioninspect-generate` after installing
`.[dev]` in the Python 3.12 virtual environment. The output lives under
`data/synthetic/` and is ignored by Git. The tracked examples and default split
statistics live under `docs/`.

The default run on Linux Mint 22.3 and Python 3.12.3 generated 1,200 images
across 200 base surfaces. It yielded 840 train, 180 validation, and 180 test
images. The output occupied approximately 89.1 MB and included 97 blurred and
103 underexposed images. All image and mask pairs and their bounding boxes were
validated. The full runs yielded identical files. Six pytest cases, Ruff lint
and format checks, and `pip check` passed.

## Next milestone

v0.2.0 adds image validation, preprocessing, and capture quality assessment.
