import numpy as np
from test_preprocessing import encoded

from visioninspect.detection import DetectorConfig, detect_mask
from visioninspect.preprocessing import prepare_image


def test_detector_clean_and_visible_anomaly():
    rng = np.random.default_rng(5)
    clean = rng.integers(125, 135, (256, 256), dtype=np.uint8)
    assert not detect_mask(prepare_image(encoded(clean))).any()
    clean[100:104, 50:155] = 70
    result = detect_mask(prepare_image(encoded(clean)))
    assert set(np.unique(result)) == {0, 255}
    assert np.count_nonzero(result[100:104, 50:155]) > 300
    strict = DetectorConfig(luminance_threshold=100)
    assert not detect_mask(prepare_image(encoded(clean)), strict).any()
