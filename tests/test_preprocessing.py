from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from visioninspect.preprocessing import InvalidImage, prepare_image


def encoded(pixels: np.ndarray, fmt: str = "PNG") -> bytes:
    stream = BytesIO()
    Image.fromarray(pixels).save(stream, format=fmt)
    return stream.getvalue()


def test_preprocessing_preserves_original_and_aspect_ratio():
    rng = np.random.default_rng(8)
    pixels = rng.integers(75, 175, (256, 512, 3), dtype=np.uint8)
    result = prepare_image(encoded(pixels))
    np.testing.assert_array_equal(result.original_rgb, pixels)
    assert result.rgb.shape == (128, 256, 3)
    assert result.normalized.shape == result.grayscale.shape == (128, 256)
    assert not result.quality.reasons


@pytest.mark.parametrize("brightness, reason", [(25, "Underexposed"), (240, "Overexposed")])
def test_unsuitable_captures(brightness, reason):
    result = prepare_image(encoded(np.full((256, 256), brightness, dtype=np.uint8)))
    assert any(reason in message for message in result.quality.reasons)
    assert any("blurry" in message for message in result.quality.reasons)


@pytest.mark.parametrize(
    "content",
    [
        b"broken image",
        encoded(np.zeros((32, 32), dtype=np.uint8)),
        encoded(np.zeros((64, 64), dtype=np.uint8), "GIF"),
        encoded(np.zeros((64, 64), dtype=np.uint8))[:48],
    ],
)
def test_rejects_invalid_images(content):
    with pytest.raises(InvalidImage):
        prepare_image(content)
