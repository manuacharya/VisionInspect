"""Generate, train, and benchmark the fixed VisionInspect pipeline on synthetic captures."""

import argparse
import json
import os
import platform
import resource
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from visioninspect.batch import MAX_BATCH_IMAGES, run_batch
from visioninspect.classification import DefectModel, load_model, train_models
from visioninspect.data import CATEGORIES, DEFAULT_BASE_SURFACES, DEFAULT_SEED, generate_dataset
from visioninspect.database import InspectionStore
from visioninspect.detection import detect_mask, manifest_rows
from visioninspect.inspection import InspectionConfig, Outcome, inspect
from visioninspect.segmentation import localize, pixel_counts, scores

COHORTS = ("normal", "poor_quality", "noise_and_lighting", "unseen_texture")
PACKAGES = ("numpy", "opencv-python-headless", "Pillow", "scikit-image", "scikit-learn", "joblib")
CONFIG = InspectionConfig()


@dataclass(frozen=True)
class Observation:
    category: str
    predicted: str
    area_px: int
    quality: str
    quality_flagged: bool
    expected: Outcome
    decision: Outcome
    counts: tuple[int, int, int]
    latency_ms: float


def reference(row: dict[str, str]) -> Outcome:
    """Use generator labels to define a simulated inspection policy."""
    if row["quality"] != "normal":
        return Outcome.REVIEW_REQUIRED
    if row["category"] == "clean":
        return Outcome.PASS
    return Outcome.REVIEW_REQUIRED if row["severity"] == "minor" else Outcome.FAIL


def transformed(content: bytes, row: dict[str, str], cohort: str, index: int) -> bytes:
    pixels = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    y, x = np.mgrid[0 : pixels.shape[0], 0 : pixels.shape[1]]
    if cohort == "noise_and_lighting":
        rng = np.random.default_rng(index + 1000)
        change = rng.normal(0, 8, x.shape) + rng.choice([-1, 1]) * (48 * x / (x.shape[1] - 1) - 24)
    else:
        surface_number = int(row["base_surface_id"].rsplit("-", 1)[-1])
        rng = np.random.default_rng(surface_number + 2000)
        phase_a, phase_b = rng.uniform(0, 2 * np.pi, 2)
        change = 7 * np.sin(2 * np.pi * (x + y) / 15 + phase_a)
        change += 5 * np.sin(2 * np.pi * (x - y) / 21 + phase_b)
    rgb = np.clip(pixels.astype(np.float32) + change[..., None], 0, 255).astype(np.uint8)
    success, encoded = cv2.imencode(".png", rgb)
    if not success:
        raise RuntimeError("Could not encode benchmark perturbation.")
    return encoded.tobytes()


def observe(
    content: bytes, truth: np.ndarray, row: dict[str, str], model: DefectModel
) -> Observation:
    started = perf_counter()
    result = inspect(content, model, CONFIG)
    latency_ms = (perf_counter() - started) * 1000
    localized = result.localization
    prediction = result.prediction
    if localized is None or prediction is None:
        # Measure detector/classifier independently of the deployed capture-quality gate.
        localized = localize(result.prepared, detect_mask(result.prepared, CONFIG.detector))
        prediction = model.predict(result.prepared, localized)
    return Observation(
        row["category"],
        prediction.category,
        int(row["defect_area_px"]),
        row["quality"],
        bool(result.prepared.quality.reasons),
        reference(row),
        result.decision.outcome,
        pixel_counts(truth, localized.mask),
        latency_ms,
    )


def summarize(rows: list[Observation]) -> dict:
    if not rows:
        raise ValueError("Benchmark cohorts must contain images.")
    categories = [category for category in CATEGORIES if any(r.category == category for r in rows)]
    defective = [row for row in rows if row.area_px > 0]
    clean = [row for row in rows if row.area_px == 0]
    labels = [row.category for row in rows]
    predictions = [row.predicted for row in rows]
    decisions = [row.decision for row in rows]
    outcomes = [outcome.value for outcome in Outcome]
    per_image = [scores(*row.counts) for row in rows]
    ms = [row.latency_ms for row in rows]
    return {
        "images": len(rows),
        "defective_images": len(defective),
        "clean_images": len(clean),
        "class_support": dict(Counter(labels)),
        "classification_accuracy": sum(a == b for a, b in zip(labels, predictions, strict=True))
        / len(rows),
        "classification_macro_f1": f1_score(
            labels, predictions, average="macro", labels=categories, zero_division=0
        ),
        "class_recall": {
            category: sum(r.predicted == category for r in rows if r.category == category)
            / labels.count(category)
            for category in categories
        },
        "pixel_micro": scores(
            *(sum(counts) for counts in zip(*(r.counts for r in rows), strict=True))
        ),
        "pixel_macro_iou": float(np.mean([score["iou"] for score in per_image])),
        "pixel_macro_dice": float(np.mean([score["dice"] for score in per_image])),
        "defect_detection_recall": (
            sum(row.counts[0] > 0 for row in defective) / len(defective) if defective else None
        ),
        "clean_false_rejection_rate": (
            sum(row.decision == Outcome.FAIL for row in clean) / len(clean) if clean else None
        ),
        "clean_review_rate": (
            sum(row.decision == Outcome.REVIEW_REQUIRED for row in clean) / len(clean)
            if clean
            else None
        ),
        "capture_quality_flag_rate": sum(row.quality_flagged for row in rows) / len(rows),
        "decision_accuracy": sum(row.decision == row.expected for row in rows) / len(rows),
        "decision_review_rate": decisions.count(Outcome.REVIEW_REQUIRED) / len(rows),
        "decision_outcomes": {outcome: decisions.count(outcome) for outcome in outcomes},
        "decision_confusion_matrix": confusion_matrix(
            [row.expected for row in rows], decisions, labels=outcomes
        ).tolist(),
        "latency_ms": {
            "mean": float(np.mean(ms)),
            "p50": float(np.percentile(ms, 50)),
            "p95": float(np.percentile(ms, 95)),
        },
    }


def measure_batch(dataset: Path, rows: list[dict[str, str]], model: DefectModel) -> dict:
    items = [
        (Path(row["image_path"]).name, (dataset / row["image_path"]).read_bytes())
        for row in rows
        if row["quality"] == "normal"
    ]
    store = InspectionStore(dataset.parent / "benchmark.sqlite3")
    started = perf_counter()
    processed = 0
    for start in range(0, len(items), MAX_BATCH_IMAGES):
        batch = list(run_batch(items[start : start + MAX_BATCH_IMAGES], store, model, "benchmark"))
        if any("error" in result for result in batch):
            raise RuntimeError("Could not inspect every image in the throughput benchmark.")
        processed += len(batch)
    elapsed = perf_counter() - started
    if len(store.history()) != processed:
        raise RuntimeError("Persisted batch count did not reconcile.")
    return {
        "images": processed,
        "batch_limit": MAX_BATCH_IMAGES,
        "batch_count": (processed + MAX_BATCH_IMAGES - 1) // MAX_BATCH_IMAGES,
        "seconds": elapsed,
        "images_per_second": processed / elapsed,
    }


def write_examples(dataset: Path, model: DefectModel, output: Path) -> None:
    rows = manifest_rows(dataset, "validation")
    selected = [
        next(row for row in rows if row["category"] == category and row["quality"] == "normal")
        for category in CATEGORIES
    ]
    tile = 160
    left, gap, top, row_step = 115, 6, 34, 166
    canvas = Image.new("RGB", (left + (tile + gap) * 4, top + row_step * len(selected)), "#14212b")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for col, label in enumerate(
        ("Original capture", "Ground-truth mask", "Predicted mask", "Localization")
    ):
        draw.text((left + col * (tile + gap), 8), label, fill="#e8edf2", font=font)
    for index, row in enumerate(selected):
        actual = inspect((dataset / row["image_path"]).read_bytes(), model, CONFIG)
        if actual.localization is None:
            raise RuntimeError("The representative normal capture did not pass the quality gate.")
        y = top + index * row_step
        draw.text((8, y + 6), row["category"].title(), fill="#e8edf2", font=font)
        with Image.open(dataset / row["mask_path"]) as mask:
            panels = (
                Image.fromarray(actual.prepared.original_rgb),
                mask,
                Image.fromarray(actual.localization.mask),
                Image.fromarray(actual.localization.annotated_rgb),
            )
            for col, panel in enumerate(panels):
                canvas.paste(
                    panel.resize((tile, tile), Image.Resampling.NEAREST),
                    (left + col * (tile + gap), y),
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)


def environment() -> dict:
    cpu_info = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    cpu = next(line.split(":", 1)[1].strip() for line in cpu_info if line.startswith("model name"))
    return {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "available_cpu_affinity": len(os.sched_getaffinity(0)),
        "ram_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "packages": {package: version(package) for package in PACKAGES},
        "opencv_threads": cv2.getNumThreads(),
        "max_numerical_threads": 1,
    }


def run(work: Path, examples: Path | None) -> dict:
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        dataset = work / "synthetic"
        started = perf_counter()
        generate_dataset(dataset, DEFAULT_SEED, DEFAULT_BASE_SURFACES)
        generation_seconds = perf_counter() - started
        print(f"Generated dataset in {generation_seconds:.2f} s", file=sys.stderr, flush=True)
        statistics = json.loads((dataset / "statistics.json").read_text(encoding="utf-8"))
        statistics["bytes_on_disk"] = sum(
            path.stat().st_size for path in dataset.rglob("*") if path.is_file()
        )
        model_path = work / "champion.joblib"
        started = perf_counter()
        training = train_models(dataset, model_path)
        training_seconds = perf_counter() - started
        model = load_model(model_path)
        print(
            f"Trained and evaluated models in {training_seconds:.2f} s", file=sys.stderr, flush=True
        )
        rows = manifest_rows(dataset, "test")
        surfaces = {
            split: {row["base_surface_id"] for row in manifest_rows(dataset, split)}
            for split in statistics["splits"]
        }
        if sum(map(len, surfaces.values())) != len(set.union(*surfaces.values())):
            raise RuntimeError("Base surfaces overlap across splits.")
        warmup = next(
            row for row in rows if row["category"] == "clean" and row["quality"] == "normal"
        )
        for _ in range(5):
            inspect((dataset / warmup["image_path"]).read_bytes(), model, CONFIG)
        sets: dict[str, list[Observation]] = {name: [] for name in COHORTS}
        for index, row in enumerate(rows):
            content = (dataset / row["image_path"]).read_bytes()
            truth = cv2.imread(str(dataset / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if row["quality"] == "normal":
                sets["normal"].append(observe(content, truth, row, model))
                for name in ("noise_and_lighting", "unseen_texture"):
                    sets[name].append(
                        observe(transformed(content, row, name, index), truth, row, model)
                    )
            else:
                sets["poor_quality"].append(observe(content, truth, row, model))

        normal = sets["normal"]
        sizes = {
            "small_1_to_149_px": [row for row in normal if 0 < row.area_px < 150],
            "medium_150_to_599_px": [row for row in normal if 150 <= row.area_px < 600],
            "large_at_least_600_px": [row for row in normal if row.area_px >= 600],
        }
        batch = measure_batch(dataset, rows, model)
        result = {
            "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": environment(),
            "pipeline_config": asdict(CONFIG),
            "dataset": statistics,
            "generation_seconds": generation_seconds,
            "training_workflow_seconds": training_seconds,
            "training": training,
            "model_artifact_bytes": model_path.stat().st_size,
            "raw_test": summarize(normal + sets["poor_quality"]),
            "cohorts": {name: summarize(items) for name, items in sets.items()},
            "normal_capture_defect_sizes": {
                name: summarize(items) for name, items in sizes.items()
            },
            "poor_quality_by_capture_type": {
                quality: summarize([row for row in sets["poor_quality"] if row.quality == quality])
                for quality in ("blurred", "underexposed")
            },
            "batch_with_persistence": batch,
            "peak_benchmark_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        }
        if examples is not None:
            write_examples(dataset, model, examples)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--examples", type=Path)
    options = parser.parse_args()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".benchmark-", dir=options.output.parent) as directory:
        result = run(Path(directory), options.examples)
    options.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {options.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
