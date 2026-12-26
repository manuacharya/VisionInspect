from datetime import datetime, timezone

import pytest
from test_inspection import StubModel, plate

from visioninspect.analytics import summarize
from visioninspect.database import HistoryFilter, InspectionStore
from visioninspect.inspection import Outcome, inspect


def test_history_reinspection_reviews_and_metrics_survive_reopen(tmp_path):
    path = tmp_path / "history.sqlite3"
    store = InspectionStore(path)
    content = plate(defect=True)
    pending = inspect(content, StubModel("crack", 0.01))
    first = store.save(content, pending, "../plate.png", "batch 1")
    second = store.save(content, pending, "plate.png", "batch 2")
    clean = plate()
    clean_id = store.save(clean, inspect(clean, StubModel("clean")), "clean.png", "batch 1")
    assert len({first, second, clean_id}) == 3
    store.review(first, Outcome.FAIL, "Visible defect")
    store.review(first, Outcome.PASS, "Rechecked against sample")
    with pytest.raises(ValueError):
        store.review(clean_id, Outcome.FAIL)
    store = InspectionStore(path)
    rows = store.history()
    assert len(rows) == 3
    by_id = {row["id"]: row for row in rows}
    assert by_id[first]["filename"] == "plate.png"
    assert by_id[first]["fingerprint"] == by_id[second]["fingerprint"]
    assert by_id[first]["matching_images"] == 2
    assert by_id[first]["initial_outcome"] == Outcome.REVIEW_REQUIRED
    assert by_id[first]["final_outcome"] == Outcome.PASS
    assert [review["outcome"] for review in store.review_history(first)] == ["PASS", "FAIL"]
    original, annotated = store.artifacts(first)
    assert original.startswith(b"\x89PNG") and annotated.startswith(b"\x89PNG")
    today = datetime.now(timezone.utc).date()
    assert len(store.history(HistoryFilter(today, today, "batch 1"))) == 2
    assert not store.history(HistoryFilter(batch="' OR 1=1 --"))
    summary = summarize(rows)
    assert summary.total == 3
    assert summary.pass_rate == 2 / 3
    assert summary.review_rate == summary.first_pass_yield == 1 / 3
    assert sum(summary.final_counts.values()) == 3
    assert summary.defect_frequency == {"crack": 2}
