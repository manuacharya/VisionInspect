import numpy as np
from test_preprocessing import encoded

from visioninspect.classification import CategoryPrediction
from visioninspect.inspection import InspectionConfig, Outcome, inspect


class StubModel:
    version = "test"

    def __init__(self, category, margin=0.8):
        self.prediction = CategoryPrediction(category, margin)
        self.calls = 0

    def predict(self, image, localization):
        self.calls += 1
        return self.prediction


def plate(defect=False):
    rng = np.random.default_rng(6)
    pixels = rng.integers(123, 137, (256, 256), dtype=np.uint8)
    if defect:
        pixels[100:104, 70:145] = 65
    return encoded(pixels)


def test_clean_passes_and_long_crack_fails():
    assert inspect(plate(), StubModel("clean")).decision.outcome == Outcome.PASS
    result = inspect(plate(defect=True), StubModel("crack"))
    assert result.decision.outcome == Outcome.FAIL
    assert result.decision.severity == "severe"
    assert "Defect length exceeds limit" in result.decision.reasons


def test_ambiguous_or_below_limit_requires_review():
    content = plate(defect=True)
    assert inspect(content, StubModel("crack", 0.02)).decision.outcome == Outcome.REVIEW_REQUIRED
    strict = InspectionConfig(fail_crack_length_px=100)
    assert inspect(content, StubModel("crack"), strict).decision.outcome == Outcome.REVIEW_REQUIRED


def test_poor_capture_skips_prediction():
    model = StubModel("crack")
    result = inspect(encoded(np.full((256, 256), 25, np.uint8)), model)
    assert result.decision.outcome == Outcome.REVIEW_REQUIRED
    assert result.prediction is result.localization is None
    assert "Underexposed image" in result.decision.reasons
    assert model.calls == 0
