import csv
from io import StringIO

import pytest
from test_inspection import StubModel, plate

from visioninspect.batch import MAX_BATCH_IMAGES, csv_export, run_batch
from visioninspect.database import InspectionStore


def test_batch_persists_valid_rows_rejects_corrupt_images_and_exports(tmp_path):
    store = InspectionStore(tmp_path / "batch.sqlite3")
    content = plate()
    rows = list(
        run_batch(
            [("=plate.png", content), ("bad.png", b"corrupt"), ("=plate.png", content)],
            store,
            StubModel("clean"),
            "demo",
        )
    )
    assert [row.get("final_outcome") for row in rows] == ["PASS", None, "PASS"]
    assert rows[1]["error"]
    assert len(store.history()) == 2
    assert rows[0]["id"] != rows[2]["id"]
    exported = list(csv.DictReader(StringIO(csv_export(rows).decode())))
    assert exported[0]["filename"] == "'=plate.png"
    assert exported[1]["error"] == rows[1]["error"]
    with pytest.raises(ValueError, match="between"):
        list(
            run_batch(
                [("plate.png", content)] * (MAX_BATCH_IMAGES + 1), store, StubModel("clean"), "demo"
            )
        )
    assert len(store.history()) == 2
