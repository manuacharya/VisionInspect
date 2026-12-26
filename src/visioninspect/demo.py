"""Generate a fresh dataset and export a complete local inspection demonstration."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from visioninspect.analytics import summarize
from visioninspect.batch import csv_export, run_batch
from visioninspect.classification import load_model, train_models
from visioninspect.data import DEFAULT_BASE_SURFACES, DEFAULT_SEED, generate_dataset
from visioninspect.database import InspectionStore
from visioninspect.detection import manifest_rows
from visioninspect.inspection import Outcome
from visioninspect.reporting import export_pdf


def run_demo(output: Path) -> dict:
    output.mkdir(parents=True)
    model_path = output / "champion.joblib"
    store = InspectionStore(output / "inspections.sqlite3")
    with TemporaryDirectory(prefix=".demo-", dir=output) as temporary:
        dataset = Path(temporary) / "synthetic"
        generate_dataset(dataset, DEFAULT_SEED, DEFAULT_BASE_SURFACES)
        metrics = train_models(dataset, model_path)
        model = load_model(model_path)
        rows = manifest_rows(dataset, "validation")
        conditions = (
            ("clean", "normal", "none"),
            ("crack", "normal", "severe"),
        )
        samples = [
            next(
                row for row in rows if (row["category"], row["quality"], row["severity"]) == labels
            )
            for labels in conditions
        ]
        samples.append(next(row for row in rows if row["quality"] == "underexposed"))
        items = [
            (Path(row["image_path"]).name, (dataset / row["image_path"]).read_bytes())
            for row in samples
        ]
        results = list(run_batch(items, store, model, "demo"))
    outcomes = [row.get("initial_outcome") for row in results]
    expected = [Outcome.PASS, Outcome.FAIL, Outcome.REVIEW_REQUIRED]
    if outcomes != expected:
        raise RuntimeError(f"Demo expected {expected}; received {outcomes}.")
    pending = results[-1]["id"]
    store.review(pending, Outcome.PASS, "Simulated operator disposition for the demonstration")
    history = store.history()
    summary = summarize(history)
    report = export_pdf(store, history)
    (output / "inspection-summary.csv").write_bytes(csv_export(history))
    (output / "inspection-report.pdf").write_bytes(report)
    (output / "classifier-evaluation.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    verification = {
        "dataset_images": DEFAULT_BASE_SURFACES * len(metrics["class_order"]),
        "champion": metrics["champion"],
        "initial_outcomes": outcomes,
        "reviewed_outcome": next(row["final_outcome"] for row in history if row["id"] == pending),
        "quality": asdict(summary),
        "pdf_bytes": len(report),
    }
    (output / "demo-summary.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/demo"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        result = run_demo(args.output)
    except FileExistsError:
        parser.exit(1, "Choose a new directory for the demonstration output.\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
