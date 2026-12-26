"""Generate the synthetic VisionInspect dataset and its annotations."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from numpy.random import Generator, SeedSequence, default_rng

SIZE = 256
DEFAULT_SEED = 42
DEFAULT_BASE_SURFACES = 200
CATEGORIES = ("clean", "scratch", "crack", "pit", "contamination", "discoloration")
SPLITS = ("train", "validation", "test")
SEVERITIES = ("minor", "moderate", "severe")
QUALITY_LEVELS = ("normal", "underexposed", "blurred")
AXIS = np.linspace(-1, 1, SIZE, dtype=np.float32)


@dataclass(frozen=True)
class Annotation:
    image_id: str
    base_surface_id: str
    image_path: str
    mask_path: str
    split: str
    category: str
    severity: str
    quality: str
    x_min: int | None
    y_min: int | None
    x_max: int | None
    y_max: int | None
    defect_area_px: int


def split_surfaces(count: int, rng: Generator) -> dict[int, str]:
    validation_count = max(1, round(count * 0.15))
    test_count = max(1, round(count * 0.15))
    train_count = count - validation_count - test_count
    labels = ["train"] * train_count + ["validation"] * validation_count + ["test"] * test_count
    return dict(zip(rng.permutation(count).tolist(), labels, strict=True))


def render_surface(rng: Generator) -> np.ndarray:
    x, y = AXIS[None, :], AXIS[:, None]
    angle = rng.uniform(-0.2, 0.2)
    travel = y * np.cos(angle) + x * np.sin(angle)
    brush = rng.uniform(2, 6) * np.sin(travel * rng.uniform(95, 230) + rng.uniform(0, 6))
    brush += rng.uniform(1, 3) * np.sin(travel * rng.uniform(180, 320))
    grain = rng.normal(0, 4, (SIZE, SIZE)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (9, 3), sigmaX=1.8, sigmaY=0.4)
    cast = rng.uniform(-4, 4, (1, 1, 3)).astype(np.float32)
    return (rng.uniform(116, 178) + brush + grain)[..., None] + cast


def line_points(center: tuple[int, int], angle: float, offsets: np.ndarray) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    return np.rint(offsets @ rotation + center).astype(np.int32)


def render_defect(category: str, rng: Generator) -> tuple[np.ndarray, str, np.ndarray]:
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    if category == "clean":
        return mask, "none", np.zeros(3, dtype=np.float32)

    severity_index = int(rng.integers(len(SEVERITIES)))
    scale = (0.65, 1.0, 1.5)[severity_index] * rng.uniform(0.88, 1.12)
    center = tuple(rng.integers(80, SIZE - 80, size=2).tolist())
    angle = rng.uniform(0, 2 * np.pi)
    if category == "scratch":
        offsets = np.array([[-35, 0], [-12, -1], [12, 0], [35, 2]]) * scale
        points = line_points(center, angle, offsets)
        cv2.polylines(mask, [points], False, 255, max(1, round(2 * scale)))
        change = (52, 55, 57)
    elif category == "crack":
        offsets = np.column_stack((np.linspace(-37, 37, 10), rng.uniform(-7, 7, 10)))
        points = line_points(center, angle, offsets * scale)
        cv2.polylines(mask, [points], False, 255, max(1, round(2 * scale)))
        branch = offsets[4] + np.array([[0, 0], [8, 9], [17, 19]])
        cv2.polylines(mask, [line_points(center, angle, branch * scale)], False, 255, 1)
        change = (-73, -76, -78)
    elif category == "pit":
        axes = (round(7 * scale), round(5 * scale))
        cv2.ellipse(mask, center, axes, np.degrees(angle), 0, 360, 255, -1)
        change = (-61, -57, -55)
    else:
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        radius_variation = 0.28 if category == "contamination" else 0.10
        radii = rng.uniform(1 - radius_variation, 1 + radius_variation, size=len(angles))
        radii_scale = (19, 13) if category == "contamination" else (30, 23)
        offsets = np.column_stack((np.cos(angles), np.sin(angles))) * radii[:, None]
        points = line_points(center, angle, offsets * radii_scale * scale)
        cv2.fillPoly(mask, [points], 255)
        change = (-56, -37, -22) if category == "contamination" else (-30, -12, 23)

    return mask, SEVERITIES[severity_index], np.array(change, dtype=np.float32)


def render_capture(
    surface: np.ndarray,
    mask: np.ndarray,
    change: np.ndarray,
    quality: str,
    rng: Generator,
) -> np.ndarray:
    x, y = AXIS[None, :], AXIS[:, None]
    lighting = rng.uniform(-16, 16) * x + rng.uniform(-17, 17) * y
    lighting -= rng.uniform(0, 13) * (x**2 + y**2)
    if mask.any():
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        opacity = np.minimum(distance / 5, 1) * 0.65 + 0.35 * (mask > 0)
    else:
        opacity = mask
    image = surface + lighting[..., None] + opacity[..., None] * change
    if quality == "underexposed":
        image *= rng.uniform(0.15, 0.27)
    noise = rng.normal(0, rng.uniform(1.5, 5), (SIZE, SIZE, 1)).astype(np.float32)
    image = (image + noise).clip(0, 255).astype(np.uint8)
    if quality == "blurred":
        return cv2.GaussianBlur(image, (25, 25), sigmaX=5, sigmaY=5)
    if rng.random() < 0.25:
        return cv2.GaussianBlur(image, (3, 3), sigmaX=0.7, sigmaY=0.7)
    return image


def write_png(path: Path, pixels: np.ndarray) -> None:
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"Could not write {path}")


def write_examples(output: Path, annotations: list[Annotation]) -> None:
    examples = []
    for category in CATEGORIES:
        matches = [row for row in annotations if row.category == category]
        examples.append(next((row for row in matches if row.quality == "normal"), matches[0]))
    for quality in QUALITY_LEVELS[1:]:
        match = next((row for row in annotations if row.quality == quality), None)
        if match is not None:
            examples.append(match)

    tile_size = 144
    tile_width = 2 * tile_size + 20
    tile_height = tile_size + 42
    canvas = np.full(((len(examples) + 1) // 2 * tile_height, 2 * tile_width, 3), 24, np.uint8)
    for index, row in enumerate(examples):
        y, x = divmod(index, 2)
        y, x = y * tile_height + 31, x * tile_width + 7
        label = row.category.title()
        if row.quality != "normal":
            label = f"{label} / {row.quality}"
        panels = ((row.image_path, label), (row.mask_path, "Ground-truth mask"))
        for offset, (path, label) in enumerate(panels):
            start = x + offset * (tile_size + 6)
            cv2.putText(
                canvas, label, (start, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235,) * 3, 1
            )
            pixels = cv2.imread(str(output / path), cv2.IMREAD_COLOR)
            canvas[y : y + tile_size, start : start + tile_size] = cv2.resize(
                pixels, (tile_size, tile_size), interpolation=cv2.INTER_AREA
            )
    write_png(output / "examples.png", canvas)


def write_metadata(
    output: Path, annotations: list[Annotation], seed: int, base_surfaces: int
) -> None:
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[field.name for field in fields(Annotation)])
        writer.writeheader()
        writer.writerows(asdict(row) for row in annotations)

    splits = {}
    for split in SPLITS:
        rows = [row for row in annotations if row.split == split]
        splits[split] = {
            "images": len(rows),
            "base_surfaces": len({row.base_surface_id for row in rows}),
            "categories": dict(Counter(row.category for row in rows)),
            "severity": dict(Counter(row.severity for row in rows)),
            "quality": dict(Counter(row.quality for row in rows)),
        }
    statistics = {
        "seed": seed,
        "image_size": [SIZE, SIZE],
        "images": len(annotations),
        "base_surfaces": base_surfaces,
        "splits": splits,
    }
    (output / "statistics.json").write_text(
        json.dumps(statistics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def generate_dataset(output: Path, seed: int, base_surfaces: int) -> None:
    """Write a complete dataset to a new directory."""
    if base_surfaces < 3:
        raise ValueError("At least three base surfaces are required for three nonempty splits.")
    if seed < 0:
        raise ValueError("The seed must be nonnegative.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory.")
    output.parent.mkdir(parents=True, exist_ok=True)

    split_seed, *surface_seeds = SeedSequence(seed).spawn(base_surfaces + 1)
    assignments = split_surfaces(base_surfaces, default_rng(split_seed))
    annotations = []
    with TemporaryDirectory(prefix=".visioninspect-", dir=output.parent) as staging:
        dataset = Path(staging) / "dataset"
        (dataset / "images").mkdir(parents=True)
        (dataset / "masks").mkdir()
        for index, surface_seed in enumerate(surface_seeds):
            base_id = f"surface-{index:04d}"
            surface_rng = default_rng(surface_seed)
            surface = render_surface(surface_rng)
            review_category = surface_rng.choice(CATEGORIES)
            review_quality = str(surface_rng.choice(QUALITY_LEVELS[1:]))
            for category, variant_seed in zip(
                CATEGORIES, surface_seed.spawn(len(CATEGORIES)), strict=True
            ):
                variant_rng = default_rng(variant_seed)
                quality = review_quality if category == review_category else "normal"
                mask, severity, change = render_defect(category, variant_rng)
                image = render_capture(surface, mask, change, quality, variant_rng)
                image_id = f"{base_id}-{category}"
                image_path = f"images/{image_id}.png"
                mask_path = f"masks/{image_id}.png"
                write_png(dataset / image_path, image)
                write_png(dataset / mask_path, mask)

                area = cv2.countNonZero(mask)
                x, y, width, height = cv2.boundingRect(mask)
                box = (x, y, x + width, y + height) if area else (None, None, None, None)
                annotations.append(
                    Annotation(
                        image_id,
                        base_id,
                        image_path,
                        mask_path,
                        assignments[index],
                        category,
                        severity,
                        quality,
                        *box,
                        area,
                    )
                )
        write_metadata(dataset, annotations, seed, base_surfaces)
        write_examples(dataset, annotations)
        dataset.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--base-surfaces", type=int, default=DEFAULT_BASE_SURFACES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        generate_dataset(args.output, args.seed, args.base_surfaces)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Generated {args.base_surfaces * len(CATEGORIES):,} images and masks in {args.output}")


if __name__ == "__main__":
    main()
