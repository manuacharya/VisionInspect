"""Decode inspection images and assess capture quality."""

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_BYTES = 12 * 1024 * 1024
MIN_SIDE = 64
MAX_SIDE = 2048
FORMATS = {"PNG", "JPEG", "WEBP"}


class InvalidImage(ValueError):
    """An image could not be accepted for inspection."""


@dataclass(frozen=True)
class QualityThresholds:
    min_brightness: float = 45.0
    max_brightness: float = 220.0
    min_sharpness: float = 2.0
    max_clipped_fraction: float = 0.35


@dataclass(frozen=True)
class CaptureQuality:
    brightness: float
    sharpness: float
    clipped_fraction: float
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class PreparedImage:
    original_rgb: np.ndarray
    rgb: np.ndarray
    grayscale: np.ndarray
    normalized: np.ndarray
    quality: CaptureQuality


def decode_image(content: bytes) -> np.ndarray:
    """Validate the encoded file and return a full-sized, oriented RGB image."""
    if not 0 < len(content) <= MAX_BYTES:
        raise InvalidImage("Upload a non-empty image of at most 12 MiB.")
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in FORMATS or getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Use a single-frame PNG, JPEG, or WebP image.")
            if any(not MIN_SIDE <= side <= MAX_SIDE for side in image.size):
                raise InvalidImage(f"Image sides must be between {MIN_SIDE} and {MAX_SIDE} pixels.")
            image.verify()
        with Image.open(BytesIO(content)) as image:
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise InvalidImage("The image could not be decoded.") from error


def assess_quality(gray: np.ndarray, thresholds: QualityThresholds) -> CaptureQuality:
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    reasons = []
    if brightness < thresholds.min_brightness:
        reasons.append("Underexposed image")
    if brightness > thresholds.max_brightness:
        reasons.append("Overexposed image")
    if clipped > thresholds.max_clipped_fraction:
        reasons.append("Too many clipped pixels")
    if sharpness < thresholds.min_sharpness:
        reasons.append("Image is too blurry or lacks texture")
    return CaptureQuality(brightness, sharpness, clipped, tuple(reasons))


def prepare_image(
    content: bytes, thresholds: QualityThresholds = QualityThresholds()
) -> PreparedImage:
    original = decode_image(content)
    height, width = original.shape[:2]
    scale = 256 / max(height, width)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    rgb = cv2.resize(
        original, (round(width * scale), round(height * scale)), interpolation=interpolation
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    quality = assess_quality(gray, thresholds)
    filtered = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.7)
    background = cv2.GaussianBlur(filtered, (0, 0), sigmaX=15)
    flattened = np.clip(filtered.astype(np.int16) - background + 128, 0, 255).astype(np.uint8)
    normalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(flattened)
    return PreparedImage(original, rgb, gray, normalized, quality)
