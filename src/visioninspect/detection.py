"""Classical surface anomaly detection from processed image pixels."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from visioninspect.preprocessing import PreparedImage, prepare_image


@dataclass(frozen=True)
class DetectorConfig:
    luminance_threshold: float = 11.0
    color_threshold: float = 7.0
    min_area: int = 16
    method: str = "residual"


def detect_mask(image: PreparedImage, config: DetectorConfig = DetectorConfig()) -> np.ndarray:
    gray = cv2.GaussianBlur(image.grayscale, (3, 3), 0.65)
    if config.method == "morphology":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        edges = cv2.dilate(cv2.Canny(gray, 20, 45), np.ones((5, 5), np.uint8)) > 0
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 17, 5
        )
        luminance = np.maximum(top, black) * (edges | (adaptive > 0))
    elif config.method == "residual":
        background = cv2.GaussianBlur(gray, (0, 0), sigmaX=14)
        luminance = cv2.absdiff(gray, background)
    else:
        raise ValueError(f"Unknown detection method: {config.method}")

    channels = image.rgb.astype(np.int16)
    chroma = np.stack(
        (channels[..., 0] - channels[..., 1], channels[..., 2] - channels[..., 1]), axis=-1
    )
    baseline = np.median(chroma, axis=(0, 1))
    color = np.max(np.abs(chroma - baseline), axis=-1)
    candidate = (
        (luminance >= config.luminance_threshold) | (color >= config.color_threshold)
    ).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= config.min_area
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def manifest_rows(dataset: Path, split: str) -> list[dict[str, str]]:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == split]


def compare_detectors(dataset: Path) -> dict[str, dict[str, float]]:
    """Compare detector configurations using normal captures in the validation split."""
    configurations = {
        "residual": DetectorConfig(luminance_threshold=8, min_area=13),
        "residual_strict": DetectorConfig(),
        "morphology": DetectorConfig(method="morphology", luminance_threshold=13, min_area=13),
    }
    totals = {name: np.zeros(4) for name in configurations}
    counts = np.zeros(2)
    for row in manifest_rows(dataset, "validation"):
        if row["quality"] != "normal":
            continue
        image = prepare_image((dataset / row["image_path"]).read_bytes())
        truth = cv2.imread(str(dataset / row["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        defective = bool(truth.any())
        counts[int(defective)] += 1
        for name, config in configurations.items():
            predicted = detect_mask(image, config) > 0
            totals[name][0] += defective and predicted.any()
            totals[name][1] += not defective and not predicted.any()
            if defective:
                totals[name][2] += np.count_nonzero(truth & predicted)
                totals[name][3] += np.count_nonzero(truth | predicted)
    if not counts.all():
        raise ValueError("Validation requires normal clean and defective captures.")
    return {
        name: {
            "clean_images": int(counts[0]),
            "defective_images": int(counts[1]),
            "recall": tp / counts[1],
            "specificity": tn / counts[0],
            "balanced_accuracy": float((tp / counts[1] + tn / counts[0]) / 2),
            "defective_micro_iou": intersection / union,
        }
        for name, (tp, tn, intersection, union) in totals.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(compare_detectors(args.dataset), indent=2))
