import numpy as np
from sklearn.ensemble import RandomForestClassifier
from test_preprocessing import encoded

from visioninspect.classification import DefectModel, load_model, save_model
from visioninspect.detection import detect_mask
from visioninspect.features import extract_features
from visioninspect.preprocessing import prepare_image
from visioninspect.segmentation import localize


def test_feature_extraction_and_artifact_round_trip(tmp_path):
    rng = np.random.default_rng(12)
    pixels = rng.integers(110, 130, (256, 256), dtype=np.uint8)
    clean = prepare_image(encoded(pixels))
    pixels[60:64, 45:100] = 200
    scratch = prepare_image(encoded(pixels))
    examples = [(image, localize(image, detect_mask(image))) for image in (clean, scratch)]
    vectors = [extract_features(*example) for example in examples]
    assert vectors[0].shape == vectors[1].shape
    assert np.isfinite(vectors).all()
    assert not np.array_equal(*vectors)
    estimator = RandomForestClassifier(n_estimators=10, random_state=42)
    estimator.fit(vectors, ["clean", "scratch"])
    model = DefectModel(estimator, "test")
    path = tmp_path / "trusted.joblib"
    save_model(path, model)
    restored = load_model(path)
    assert restored.version == "test"
    for example in examples:
        assert restored.predict(*example) == model.predict(*example)
