"""Run a bounded inspection batch and export its decision records."""

import csv
from collections.abc import Iterator, Sequence
from io import StringIO

from visioninspect.database import InspectionStore
from visioninspect.inspection import Predictor, inspect
from visioninspect.preprocessing import InvalidImage

MAX_BATCH_IMAGES = 12
MAX_BATCH_BYTES = 48 * 1024 * 1024
BATCH_FIELDS = (
    "filename",
    "id",
    "batch",
    "initial_outcome",
    "final_outcome",
    "category",
    "severity",
    "duration_ms",
    "reasons",
    "error",
)


def run_batch(
    items: Sequence[tuple[str, bytes]], store: InspectionStore, model: Predictor, batch: str
) -> Iterator[dict]:
    if not 1 <= len(items) <= MAX_BATCH_IMAGES:
        raise ValueError(f"Choose between 1 and {MAX_BATCH_IMAGES} images.")
    if sum(len(content) for _, content in items) > MAX_BATCH_BYTES:
        raise ValueError("Total batch size must be at most 48 MiB.")
    for filename, content in items:
        try:
            result = inspect(content, model)
        except InvalidImage as error:
            yield {"filename": filename, "batch": batch, "error": str(error)}
            continue
        identifier = store.save(content, result, filename, batch)
        prediction = result.prediction
        yield {
            "filename": filename,
            "id": identifier,
            "batch": batch,
            "initial_outcome": result.decision.outcome.value,
            "final_outcome": result.decision.outcome.value,
            "category": prediction.category if prediction else None,
            "severity": result.decision.severity,
            "duration_ms": round(result.duration_ms, 3),
            "reasons": " | ".join(result.decision.reasons),
        }


def csv_export(rows: list[dict], fields: tuple[str, ...] = BATCH_FIELDS) -> bytes:
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: cell(row.get(field)) for field in fields} for row in rows)
    return output.getvalue().encode("utf-8")
