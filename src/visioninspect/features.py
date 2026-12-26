"""Extract classical shape, contrast, and texture features from predicted regions."""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from visioninspect.preprocessing import PreparedImage
from visioninspect.segmentation import Localization


def extract_features(image: PreparedImage, localization: Localization) -> np.ndarray:
    mask = localization.mask > 0
    height, width = mask.shape
    regions = localization.regions
    shape = np.zeros(7)
    contrast = np.zeros(9)
    if regions:
        largest = max(regions, key=lambda region: region.area_px)
        shape = np.array(
            [
                len(regions),
                localization.affected_fraction,
                largest.area_px / mask.size,
                largest.length_px / max(height, width),
                min(largest.width, largest.height) / max(largest.width, largest.height),
                largest.circularity,
                largest.perimeter_px / max(height, width),
            ]
        )
        if (~mask).any():
            baseline = np.median(image.rgb[~mask], axis=0)
        else:
            baseline = np.median(image.rgb.reshape(-1, 3), axis=0)
        delta = image.rgb[mask] - baseline
        contrast = np.concatenate([np.percentile(delta, q, axis=0) for q in (10, 50, 90)]) / 255
        x, y = max(largest.x - 6, 0), max(largest.y - 6, 0)
        x_end = min(largest.x + largest.width + 6, width)
        y_end = min(largest.y + largest.height + 6, height)
        patch = image.grayscale[y:y_end, x:x_end]
    else:
        patch = image.grayscale
    patch = cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA)
    gradients = hog(patch, orientations=8, pixels_per_cell=(12, 12), cells_per_block=(2, 2))
    lbp = local_binary_pattern(patch, 8, 1, method="uniform")
    histogram = np.bincount(lbp.astype(np.intp).ravel(), minlength=10) / lbp.size
    return np.hstack((shape, contrast, gradients, histogram))
