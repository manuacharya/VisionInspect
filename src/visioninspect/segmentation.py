"""Localize detected defects, render inspection images, and score segmentation."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visioninspect.detection import detect_mask, manifest_rows
from visioninspect.preprocessing import PreparedImage, prepare_image


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int
    area_px: int
    length_px: float
    perimeter_px: float
    circularity: float


@dataclass(frozen=True)
class Localization:
    mask: np.ndarray
    annotated_rgb: np.ndarray
    regions: tuple[Region, ...]

    @property
    def area_px(self) -> int:
        return sum(region.area_px for region in self.regions)

    @property
    def affected_fraction(self) -> float:
        return self.area_px / self.mask.size


def localize(image: PreparedImage, mask: np.ndarray) -> Localization:
    annotated = image.rgb.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        local_labels = labels[y : y + height, x : x + width]
        contours, _ = cv2.findContours(
            (local_labels == label).astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
            offset=(x, y),
        )
        perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
        contour_area = sum(cv2.contourArea(contour) for contour in contours)
        length = max(max(cv2.minAreaRect(contour)[1]) for contour in contours) + 1
        circularity = 4 * np.pi * contour_area / perimeter**2 if perimeter else 0.0
        regions.append(Region(x, y, width, height, area, length, perimeter, float(circularity)))
        cv2.drawContours(annotated, contours, -1, (255, 183, 54), 1)
        cv2.rectangle(annotated, (x, y), (x + width - 1, y + height - 1), (255, 93, 49), 1)
    return Localization(mask, annotated, tuple(regions))


def pixel_counts(truth: np.ndarray, prediction: np.ndarray) -> tuple[int, int, int]:
    if truth.shape != prediction.shape:
        raise ValueError("Ground-truth and predicted masks must have the same shape.")
    expected = truth > 0
    predicted = prediction > 0
    return (
        int(np.count_nonzero(expected & predicted)),
        int(np.count_nonzero(~expected & predicted)),
        int(np.count_nonzero(expected & ~predicted)),
    )


def scores(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    union = tp + fp + fn
    return {
        "iou": tp / union if union else 1.0,
        "dice": 2 * tp / (union + tp) if union else 1.0,
        "pixel_precision": tp / (tp + fp) if tp + fp else None,
        "pixel_recall": tp / (tp + fn) if tp + fn else None,
    }


def evaluate_segmentation(dataset: Path) -> dict:
    rows = []
    for row in manifest_rows(dataset, "test"):
        image = prepare_image((dataset / row["image_path"]).read_bytes())
        prediction = detect_mask(image)
        truth = cv2.imread(str(dataset / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        rows.append((row, pixel_counts(truth, prediction)))
    cohorts = {
        "all": rows,
        "normal_capture": [item for item in rows if item[0]["quality"] == "normal"],
        "defective": [item for item in rows if item[0]["category"] != "clean"],
    }
    result = {}
    for name, entries in cohorts.items():
        if not entries:
            continue
        values = [counts for _, counts in entries]
        per_image = [scores(*counts) for counts in values]
        clean = [counts for row, counts in entries if row["category"] == "clean"]
        result[name] = {
            "images": len(entries),
            "clean_images": len(clean),
            "clean_false_positives": sum(fp > 0 for _, fp, _ in clean),
            "micro": scores(*(sum(value) for value in zip(*values, strict=True))),
            "macro_iou": float(np.mean([entry["iou"] for entry in per_image])),
            "macro_dice": float(np.mean([entry["dice"] for entry in per_image])),
        }
    return result


def write_example(dataset: Path, output: Path) -> None:
    row = next(
        row
        for row in manifest_rows(dataset, "validation")
        if row["category"] == "crack" and row["quality"] == "normal"
    )
    image = prepare_image((dataset / row["image_path"]).read_bytes())
    localized = localize(image, detect_mask(image))
    panels = [
        image.rgb,
        cv2.cvtColor(image.normalized, cv2.COLOR_GRAY2RGB),
        cv2.cvtColor(localized.mask, cv2.COLOR_GRAY2RGB),
        localized.annotated_rgb,
    ]
    for title, panel in zip(
        ("Original", "Normalized", "Predicted mask", "Localized"), panels, strict=True
    ):
        cv2.putText(panel, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (250, 250, 250), 1)
    if not cv2.imwrite(str(output), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--example", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.example:
        write_example(args.dataset, args.example)
    print(json.dumps(evaluate_segmentation(args.dataset), indent=2))
