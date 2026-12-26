import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from visioninspect.data import CATEGORIES, QUALITY_LEVELS, SEVERITIES, SIZE, generate_dataset


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("generated") / "dataset"
    generate_dataset(output, seed=42, base_surfaces=6)
    return output


def test_reproducibility(dataset: Path, tmp_path: Path) -> None:
    repeat = tmp_path / "repeat"
    generate_dataset(repeat, seed=42, base_surfaces=6)
    original_files = {path.relative_to(dataset) for path in dataset.rglob("*") if path.is_file()}
    repeat_files = {path.relative_to(repeat) for path in repeat.rglob("*") if path.is_file()}
    assert original_files == repeat_files
    for relative in original_files:
        assert (dataset / relative).read_bytes() == (repeat / relative).read_bytes(), relative

    other_seed = tmp_path / "other"
    generate_dataset(other_seed, seed=43, base_surfaces=6)
    sample = Path("images/surface-0000-clean.png")
    assert (dataset / sample).read_bytes() != (other_seed / sample).read_bytes()


def test_annotations_match_decoded_images_and_masks(dataset: Path) -> None:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["image_id"] for row in rows}) == 36

    for row in rows:
        image = cv2.imread(str(dataset / row["image_path"]), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(dataset / row["mask_path"]), cv2.IMREAD_UNCHANGED)
        assert image.shape == (SIZE, SIZE, 3) and image.dtype == np.uint8
        assert mask.shape == (SIZE, SIZE) and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 255}
        ys, xs = np.nonzero(mask)
        assert int(row["defect_area_px"]) == len(xs)
        bounds = tuple(row[key] for key in ("x_min", "y_min", "x_max", "y_max"))
        if row["category"] == "clean":
            assert len(xs) == 0
            assert bounds == ("", "", "", "")
            assert row["severity"] == "none"
        else:
            assert len(xs) > 0
            assert tuple(map(int, bounds)) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            assert row["severity"] in SEVERITIES


def test_split_integrity_and_statistics(dataset: Path) -> None:
    with (dataset / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    surfaces = defaultdict(list)
    for row in rows:
        surfaces[row["base_surface_id"]].append(row)
    assert len(surfaces) == 6
    for variants in surfaces.values():
        assert len({row["split"] for row in variants}) == 1
        assert sorted(row["category"] for row in variants) == sorted(CATEGORIES)
        assert [row["quality"] for row in variants].count("normal") == 5
        assert {row["quality"] for row in variants} <= set(QUALITY_LEVELS)

    statistics = json.loads((dataset / "statistics.json").read_text(encoding="utf-8"))
    assert statistics["images"] == len(rows)
    assert statistics["base_surfaces"] == len(surfaces)
    assert set(statistics["splits"]) == {"train", "validation", "test"}
    for split, counts in statistics["splits"].items():
        split_rows = [row for row in rows if row["split"] == split]
        assert counts["images"] == len(split_rows) > 0
        assert counts["base_surfaces"] == len({row["base_surface_id"] for row in split_rows})
        for key, field in (("categories", "category"), ("quality", "quality")):
            expected = {entry[field] for entry in split_rows}
            assert counts[key] == {
                label: sum(row[field] == label for row in split_rows) for label in expected
            }
    assert cv2.imread(str(dataset / "examples.png")) is not None


def test_existing_output_is_preserved(dataset: Path) -> None:
    manifest = dataset / "manifest.csv"
    previous_content = manifest.read_bytes()
    with pytest.raises(FileExistsError, match="Output already exists"):
        generate_dataset(dataset, seed=43, base_surfaces=7)
    assert manifest.read_bytes() == previous_content


@pytest.mark.parametrize(("seed", "surfaces"), [(-1, 6), (42, 2)])
def test_invalid_arguments_leave_no_output(tmp_path: Path, seed: int, surfaces: int) -> None:
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        generate_dataset(output, seed, surfaces)
    assert not output.exists()
