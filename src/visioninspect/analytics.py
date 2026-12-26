"""Compute reconciled quality indicators from persisted inspections."""

from collections import Counter
from dataclasses import dataclass
from statistics import mean

from visioninspect.inspection import Outcome


@dataclass(frozen=True)
class QualitySummary:
    total: int
    final_counts: dict[str, int]
    initial_counts: dict[str, int]
    pass_rate: float
    failure_rate: float
    review_rate: float
    first_pass_yield: float
    mean_duration_ms: float
    defect_frequency: dict[str, int]
    severity_frequency: dict[str, int]


def summarize(rows: list[dict]) -> QualitySummary:
    total = len(rows)
    initial = Counter(row["initial_outcome"] for row in rows)
    final = Counter(row["final_outcome"] for row in rows)
    defects = Counter(row["category"] for row in rows if row["category"] not in (None, "clean"))
    severity = Counter(row["severity"] for row in rows)
    return QualitySummary(
        total,
        {outcome.value: final[outcome] for outcome in Outcome},
        {outcome.value: initial[outcome] for outcome in Outcome},
        final[Outcome.PASS] / total if total else 0.0,
        final[Outcome.FAIL] / total if total else 0.0,
        final[Outcome.REVIEW_REQUIRED] / total if total else 0.0,
        initial[Outcome.PASS] / total if total else 0.0,
        mean(row["duration_ms"] for row in rows) if total else 0.0,
        dict(defects),
        dict(severity),
    )
