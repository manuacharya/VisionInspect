import numpy as np
from test_preprocessing import encoded

from visioninspect.preprocessing import prepare_image
from visioninspect.segmentation import localize, pixel_counts, scores


def test_localization_reports_bounded_regions_and_area():
    image = prepare_image(encoded(np.full((256, 256), 120, np.uint8)))
    mask = np.zeros(image.grayscale.shape, dtype=np.uint8)
    mask[250:256, 253:256] = 255
    mask[3:5, 8:12] = 255
    result = localize(image, mask)
    assert result.area_px == 26
    assert result.affected_fraction == 26 / mask.size
    assert not np.array_equal(result.annotated_rgb, image.rgb)
    edge = next(region for region in result.regions if region.x == 253)
    assert (edge.x + edge.width, edge.y + edge.height) == (256, 256)
    assert edge.length_px >= 6


def test_segmentation_scores_cover_empty_and_partial_overlap():
    truth, predicted = np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1])
    assert scores(*pixel_counts(truth, predicted)) == {
        "iou": 1 / 3,
        "dice": 0.5,
        "pixel_precision": 0.5,
        "pixel_recall": 0.5,
    }
    assert scores(0, 0, 0) == {
        "iou": 1.0,
        "dice": 1.0,
        "pixel_precision": None,
        "pixel_recall": None,
    }
    assert scores(0, 0, 2)["iou"] == 0
    assert scores(0, 2, 0)["pixel_recall"] is None
