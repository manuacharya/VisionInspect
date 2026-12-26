# VisionInspect

*See Defects. Ensure Quality.*

VisionInspect is a CPU-friendly visual quality inspection project for simulated machined
metal plates. Version 0.1.0 generates the synthetic dataset and its ground-truth annotations.

## Generate the dataset

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
visioninspect-generate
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
Dependencies for upcoming inspection features are pinned in the optional `inspection` extra.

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
