"""Tests for the Path B (provenance) synthetic dataset generator and the
Ridge regression -> ONNX export/validation path in `train_spatial.py`.

Mirrors `test_kmer.py`'s rigor: determinism/shape checks on the synthetic
generator, plus an end-to-end (small-scale) train -> export -> validate run
to guard the ONNX-vs-sklearn regression agreement gate that
`flow_spatial.py`'s `parity_validate` task relies on.
"""

from __future__ import annotations

import numpy as np
import pytest

import train_spatial
from synth_geo_data import REGION_CENTERS, REGION_MOTIFS, REGION_NAMES, generate_geo_dataset


def test_region_metadata_is_consistent():
    assert len(REGION_NAMES) == len(REGION_CENTERS) == len(REGION_MOTIFS) == 5
    for lat, lon in REGION_CENTERS:
        assert -90.0 <= lat <= 90.0
        assert -180.0 <= lon <= 180.0


def test_generate_geo_dataset_shapes():
    sequences, coordinates = generate_geo_dataset(n_per_region=10, seed=42)
    assert len(sequences) == len(coordinates) == 10 * len(REGION_NAMES)
    for lat, lon in coordinates:
        assert isinstance(lat, float) and isinstance(lon, float)


def test_generate_geo_dataset_is_deterministic_given_seed():
    seqs_a, coords_a = generate_geo_dataset(n_per_region=20, seed=7)
    seqs_b, coords_b = generate_geo_dataset(n_per_region=20, seed=7)
    assert seqs_a == seqs_b
    assert coords_a == coords_b


def test_generate_geo_dataset_differs_across_seeds():
    _, coords_a = generate_geo_dataset(n_per_region=20, seed=1)
    _, coords_b = generate_geo_dataset(n_per_region=20, seed=2)
    assert coords_a != coords_b


def test_jitter_keeps_coordinates_near_region_center():
    # Large sample per region so the empirical mean converges tightly on the
    # region center despite the Gaussian jitter.
    _, coordinates = generate_geo_dataset(n_per_region=500, seed=42)
    n_per_region = 500
    for region_idx, (center_lat, center_lon) in enumerate(REGION_CENTERS):
        region_coords = coordinates[region_idx * n_per_region : (region_idx + 1) * n_per_region]
        mean_lat = sum(c[0] for c in region_coords) / len(region_coords)
        mean_lon = sum(c[1] for c in region_coords) / len(region_coords)
        assert mean_lat == pytest.approx(center_lat, abs=0.05)
        assert mean_lon == pytest.approx(center_lon, abs=0.05)


def test_train_export_and_validate_onnx_regression_agrees_with_sklearn(tmp_path):
    sequences, coordinates = train_spatial.generate_data(seed=123, n_per_region=60)
    X = train_spatial.featurize(sequences)
    y = np.array(coordinates, dtype=np.float64)

    reg, metrics = train_spatial.train_model(X, y, seed=123)
    # Sanity floor: the fitted model should beat the mean-coordinate baseline.
    assert metrics["test_mean_error_km"] < metrics["baseline_mean_error_km"]

    onnx_path = tmp_path / "tree_provenance_model.onnx"
    train_spatial.export_onnx(reg, onnx_path)
    assert onnx_path.stat().st_size > 0

    max_abs_diff = train_spatial.validate_onnx(reg, metrics["X_test"], onnx_path)
    assert max_abs_diff <= 1e-3


def test_haversine_km_zero_for_identical_points():
    coords = np.array([[50.8, -1.6], [48.4, 2.7]])
    distances = train_spatial.haversine_km(coords, coords)
    assert np.allclose(distances, 0.0, atol=1e-9)


def test_haversine_km_roughly_matches_known_distance():
    # New Forest, UK to Fontainebleau, FR is roughly 400-450 km great-circle.
    a = np.array([[50.8, -1.6]])
    b = np.array([[48.4, 2.7]])
    distance = train_spatial.haversine_km(a, b)[0]
    assert 350.0 < distance < 500.0
