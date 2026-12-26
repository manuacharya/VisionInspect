"""Run a visual inspection and assign a configurable quality decision."""

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Protocol

import cv2

from visioninspect.classification import CategoryPrediction
from visioninspect.detection import DetectorConfig, detect_mask
from visioninspect.preprocessing import PreparedImage, QualityThresholds, prepare_image
from visioninspect.segmentation import Localization, localize


class Outcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True)
class InspectionConfig:
    quality: QualityThresholds = QualityThresholds()
    detector: DetectorConfig = DetectorConfig()
    min_model_margin: float = 0.12
    fail_area_fraction: float = 0.009
    fail_length_px: float = 50.0
    fail_crack_length_px: float = 32.0
    fail_region_count: int = 4

    def __post_init__(self) -> None:
        if self.min_model_margin < 0 or not 0 < self.fail_area_fraction <= 1:
            raise ValueError("Margin and area thresholds are out of range.")
        if min(self.fail_length_px, self.fail_crack_length_px, self.fail_region_count) <= 0:
            raise ValueError("Length and region count thresholds must be positive.")


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    severity: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class Inspection:
    prepared: PreparedImage
    localization: Localization | None
    prediction: CategoryPrediction | None
    decision: Decision
    model_version: str
    duration_ms: float


class Predictor(Protocol):
    @property
    def version(self) -> str: ...

    def predict(self, image: PreparedImage, localization: Localization) -> CategoryPrediction: ...


def decide(
    localization: Localization,
    prediction: CategoryPrediction,
    config: InspectionConfig,
) -> Decision:
    if not localization.regions:
        if prediction.category == "clean" and prediction.margin >= config.min_model_margin:
            return Decision(Outcome.PASS, "none", ("No significant localized anomaly",))
        return Decision(
            Outcome.REVIEW_REQUIRED, "unknown", ("No localized region supports a clear decision",)
        )

    maximum_length = max(region.length_px for region in localization.regions)
    length_limit = (
        config.fail_crack_length_px if prediction.category == "crack" else config.fail_length_px
    )
    limits = (
        (localization.affected_fraction / config.fail_area_fraction, "Affected area exceeds limit"),
        (maximum_length / length_limit, "Defect length exceeds limit"),
        (len(localization.regions) / config.fail_region_count, "Region count reaches limit"),
    )
    score = max(ratio for ratio, _ in limits)
    severity = "severe" if score >= 1.5 else "moderate" if score >= 1 else "minor"
    if prediction.category == "clean" or prediction.margin < config.min_model_margin:
        return Decision(
            Outcome.REVIEW_REQUIRED, severity, ("Ambiguous anomaly or low classifier margin",)
        )
    reasons = tuple(reason for ratio, reason in limits if ratio >= 1)
    if reasons:
        return Decision(Outcome.FAIL, severity, reasons)
    return Decision(Outcome.REVIEW_REQUIRED, severity, ("Localized anomaly below failure limits",))


def inspect(
    content: bytes, model: Predictor, config: InspectionConfig = InspectionConfig()
) -> Inspection:
    start = perf_counter()
    prepared = prepare_image(content, config.quality)
    if prepared.quality.reasons:
        decision = Decision(Outcome.REVIEW_REQUIRED, "unknown", prepared.quality.reasons)
        return Inspection(prepared, None, None, decision, model.version, elapsed(start))
    localization = localize(prepared, detect_mask(prepared, config.detector))
    prediction = model.predict(prepared, localization)
    decision = decide(localization, prediction, config)
    if localization.regions:
        cv2.putText(
            localization.annotated_rgb,
            prediction.category,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 183, 54),
            1,
        )
    return Inspection(prepared, localization, prediction, decision, model.version, elapsed(start))


def elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000
