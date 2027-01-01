import zipfile

import pytest

from scripts.prepare_dataset import (
    compute_split_counts,
    landmarks_to_normalized_box,
    norm_box_to_yolo,
    safe_extract_zip,
)


def test_safe_extract_zip_extracts_normal_member(tmp_path):
    archive = tmp_path / "safe.zip"
    destination = tmp_path / "out"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("nested/sample.txt", "hello")

    safe_extract_zip(archive, destination)

    assert (destination / "nested" / "sample.txt").read_text() == "hello"


def test_safe_extract_zip_blocks_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.zip"
    destination = tmp_path / "out"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../outside.txt", "must not escape")

    with pytest.raises(ValueError, match="Blocked unsafe zip entry"):
        safe_extract_zip(archive, destination)

    assert not (tmp_path / "outside.txt").exists()


def test_landmark_box_is_padded_and_clamped():
    points = [
        type("Point", (), {"x": x, "y": y})()
        for x, y in [(0.0, 0.2), (0.8, 0.9), (0.3, 0.5)]
    ]

    box = landmarks_to_normalized_box(points, margin=0.25)

    assert box == pytest.approx((0.0, 0.025, 1.0, 1.0))


def test_norm_box_to_yolo_returns_center_and_extent():
    assert norm_box_to_yolo(0.2, 0.1, 0.8, 0.7) == pytest.approx(
        (0.5, 0.4, 0.6, 0.6)
    )


@pytest.mark.parametrize(
    ("sample_count", "expected"),
    [(0, (0, 0, 0)), (1, (1, 0, 0)), (2, (2, 0, 0)), (10, (8, 1, 1)), (100, (80, 10, 10))],
)
def test_compute_split_counts(sample_count, expected):
    assert compute_split_counts(sample_count, (0.8, 0.1, 0.1)) == expected
