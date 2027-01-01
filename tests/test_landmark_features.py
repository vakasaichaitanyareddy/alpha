from types import SimpleNamespace

import numpy as np
import pytest

from scripts.extract_landmarks import (
    GEO_FEATURE_DIM,
    build_features_batch,
    normalize_landmarks_3d,
)


def _landmarks():
    # A deterministic, non-degenerate 21-joint hand-like point cloud.
    return [
        SimpleNamespace(
            x=(index % 5) * 0.03 + (index // 5) * 0.01,
            y=(index // 5) * 0.08 + (index % 3) * 0.01,
            z=(index % 4) * 0.005,
        )
        for index in range(21)
    ]


def test_normalize_landmarks_centers_and_scales_points():
    normalized = normalize_landmarks_3d(_landmarks())

    assert normalized.shape == (21, 3)
    assert normalized.dtype == np.float32
    np.testing.assert_allclose(normalized[0], np.zeros(3), atol=1e-7)
    assert np.linalg.norm(normalized, axis=1).max() == pytest.approx(1.0)


def test_feature_builder_has_expected_modes_and_finite_values():
    points = normalize_landmarks_3d(_landmarks())

    raw = build_features_batch(points, mode="raw63")
    geometric = build_features_batch(points, mode="geo")

    assert raw.shape == (1, 63)
    assert geometric.shape == (1, GEO_FEATURE_DIM)
    assert GEO_FEATURE_DIM == 110
    assert np.isfinite(geometric).all()


def test_feature_builder_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported feature mode"):
        build_features_batch(np.zeros((21, 3), dtype=np.float32), mode="other")
