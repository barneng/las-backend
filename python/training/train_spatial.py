"""Offline training entrypoint (Python) for the tree provenance / origin
regressor (Path B).

Mirrors `train.py`'s structure exactly, so `flow_spatial.py` can wrap each
step in a Prefect `@task` the same way `flow.py` does for Path A. Per the
project brief's training/inference split: this script trains a model in
Python, validates it, and compiles it to ONNX for the Kotlin production
inference workers (`OnnxSpatialPredictor`) to load and execute natively via
the ONNX Runtime Java API.

Reuses `train.run_qc` (label-type-agnostic — it only zips/filters, so it
works unchanged whether the label is a species index or a (lat, lon) tuple)
and `train.featurize` / `kmer.kmer_vector` (the featurization contract is
identical across both prediction paths). Unlike Path A's `LogisticRegression`
classifier, Path B fits a `RandomForestRegressor` — a linear regressor
underfits the discrete-region-cluster structure of the (lat, lon) target
too much to be worth deploying (see `train_model`'s docstring).

Usage:
    .venv/bin/python train_spatial.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import train as train_mod
from synth_geo_data import REGION_CENTERS, REGION_NAMES, generate_geo_dataset

SEED = 42
K = 3
FEATURE_DIM = 4**K
N_TARGETS = 2  # (latitude, longitude)

# RandomForestRegressor hyperparameters. Per the project brief, genomic-marker
# models favor tree ensembles (Scikit-Learn/LightGBM) over deep sequence
# alignment; a shallow forest here fits the composition-bias signal cleanly
# with no train/test generalization gap (verified in train_model's metrics),
# unlike a linear regressor, which underfits the discrete-region-cluster
# structure of the target too much to be worth deploying.
N_ESTIMATORS = 200
MAX_DEPTH = 4

# Same lenient QC thresholds as train.py — guardrails against pathological
# inputs, not tuned filters (see synth_geo_data.py's generation parameters).
MIN_SEQUENCE_LENGTH = 50
MAX_NON_ACGT_FRACTION = 0.05

EARTH_RADIUS_KM = 6371.0


def _repo_root() -> Path:
    """Resolves the repository root relative to this file's own location
    (NOT the current working directory) — this file lives at
    <repo_root>/python/training/train_spatial.py, so walking up two parents
    gives the repo root.
    """
    return Path(__file__).resolve().parents[2]


def model_output_path() -> Path:
    """Path to the ONNX model consumed by the Kotlin inference worker's
    `OnnxSpatialPredictor`.
    """
    return (
        _repo_root()
        / "jvm"
        / "inference"
        / "src"
        / "main"
        / "resources"
        / "models"
        / "tree_provenance_model.onnx"
    )


def generate_data(
    seed: int = SEED,
    n_per_region: int = 750,
    source: str = "synthetic",
    refresh_cache: bool = False,
) -> tuple[list[str], list[tuple[float, float]]]:
    """Step 1: obtain the labeled dataset.

    `source="synthetic"` (default): generates a deterministic synthetic
    dataset via `synth_geo_data.generate_geo_dataset` — `n_per_region`
    sequences per named micro-region, exactly, each labeled with its
    region's center plus Gaussian jitter.

    `source="ncbi"`: fetches real sequences from NCBI GenBank that carry a
    parsable `/lat_lon` collection-site qualifier, via
    `ncbi_source.fetch_geo_dataset` — real coordinates, no synthetic jitter.
    `n_per_region` is used as a per-species fetch cap (not an exact count;
    only a minority of records carry usable coordinates, see
    `ncbi_source`'s module docstring), and there are no fixed named regions
    in this case. `seed` is ignored. `refresh_cache` forces re-fetching from
    NCBI instead of reusing any cached raw records.

    Returns (sequences, coordinates) — parallel lists; coordinates are
    (latitude, longitude) tuples.
    """
    if source == "synthetic":
        return generate_geo_dataset(n_per_region=n_per_region, seed=seed)
    elif source == "ncbi":
        import ncbi_source

        return ncbi_source.fetch_geo_dataset(
            max_per_species=n_per_region, refresh_cache=refresh_cache
        )
    else:
        raise ValueError(f"Unknown data source: {source!r} (expected 'synthetic' or 'ncbi')")


def featurize(sequences: list[str]) -> np.ndarray:
    """Step 3: featurize every sequence via kmer.kmer_vector (k=3, 64-dim,
    L1-normalized) — identical contract to train.featurize.
    """
    return train_mod.featurize(sequences)


def haversine_km(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    """Great-circle distance (km) between parallel arrays of (lat, lon)
    pairs in decimal degrees, for reporting regression error in a more
    interpretable unit than raw degrees.
    """
    lat1, lon1 = np.radians(coords_a[:, 0]), np.radians(coords_a[:, 1])
    lat2, lon2 = np.radians(coords_b[:, 0]), np.radians(coords_b[:, 1])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def train_model(
    X: np.ndarray, y: np.ndarray, seed: int = SEED
) -> tuple[RandomForestRegressor, dict[str, Any]]:
    """Step 4: train/test split + RandomForestRegressor multi-output fit.

    `y` is shape (n_samples, 2) — columns [latitude, longitude].
    `RandomForestRegressor` supports multi-output regression natively (each
    tree predicts both targets at its leaves), so the exported ONNX graph
    has a single float32 [N, 2] output — no `MultiOutputRegressor` wrapper
    needed, which keeps the skl2onnx conversion simple.

    Returns (reg, metrics) where metrics contains train/test MAE (in
    degrees, per axis) and mean haversine error (km) on the test set.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed
    )

    reg = RandomForestRegressor(
        n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=seed, n_jobs=-1
    )
    reg.fit(X_train, y_train)
    train_preds = reg.predict(X_train)
    test_preds = reg.predict(X_test)

    train_mae = mean_absolute_error(y_train, train_preds, multioutput="raw_values")
    test_mae = mean_absolute_error(y_test, test_preds, multioutput="raw_values")

    # Baseline: always predicting the training-set mean coordinate — a sanity
    # floor the fitted model should clearly beat.
    baseline_pred = np.tile(y_train.mean(axis=0), (y_test.shape[0], 1))
    baseline_km = haversine_km(y_test, baseline_pred)
    test_km = haversine_km(y_test, test_preds)

    metrics: dict[str, Any] = {
        "train_mae_lat_deg": float(train_mae[0]),
        "train_mae_lon_deg": float(train_mae[1]),
        "test_mae_lat_deg": float(test_mae[0]),
        "test_mae_lon_deg": float(test_mae[1]),
        "test_mean_error_km": float(test_km.mean()),
        "baseline_mean_error_km": float(baseline_km.mean()),
        "X_test": X_test,
        "y_test": y_test,
        "test_preds": test_preds,
    }
    return reg, metrics


def export_onnx(reg: RandomForestRegressor, output_path: Path | str) -> None:
    """Step 5: compile the trained sklearn regressor to ONNX and write it to
    `output_path`, creating parent directories as needed.

    Unlike train.export_onnx, there's no `zipmap` option here — that's a
    classifier-only skl2onnx concept, and a regressor's single float32
    [N, 2] output needs no restructuring for the Kotlin side.

    `final_types` is passed explicitly because skl2onnx's
    `RandomForestRegressor` converter mis-declares the output shape as
    `[N, 1]` for a multi-output (2-target) forest even though the runtime
    output is correctly `[N, 2]` — ONNX Runtime logs a shape-mismatch
    warning on every inference call otherwise. Forcing the declared shape
    to match reality silences that warning without changing any values.
    """
    onnx_model = to_onnx(
        reg,
        initial_types=[("kmer_vector", FloatTensorType([None, FEATURE_DIM]))],
        final_types=[("variable", FloatTensorType([None, N_TARGETS]))],
        target_opset=15,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def validate_onnx(
    reg: RandomForestRegressor, X_sample: np.ndarray, onnx_path: Path | str, atol: float = 1e-3
) -> float:
    """Step 6: reload the exported ONNX model and confirm its predictions
    agree with sklearn's `predict()` on `X_sample` to within `atol`.

    Regression outputs are floating-point, not an argmax label, so exact
    equality (as train.validate_onnx uses for the classifier) isn't the
    right bar here — instead we assert the maximum absolute per-coordinate
    difference stays within `atol` degrees. Returns that maximum absolute
    difference.
    """
    onnx_path = str(onnx_path)
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    print("Resolved ONNX inputs:")
    for inp in session.get_inputs():
        print(f"  name={inp.name!r} shape={inp.shape} type={inp.type}")
    print("Resolved ONNX outputs:")
    for out in session.get_outputs():
        print(f"  name={out.name!r} shape={out.shape} type={out.type}")

    input_name = session.get_inputs()[0].name
    onnx_preds = np.asarray(session.run(None, {input_name: X_sample})[0])

    sklearn_preds = reg.predict(X_sample)
    max_abs_diff = float(np.max(np.abs(onnx_preds - sklearn_preds)))
    print(f"\nONNX-vs-sklearn max absolute difference (degrees): {max_abs_diff:.6f}")
    assert max_abs_diff <= atol, (
        f"ONNX predictions diverge from sklearn predict() by {max_abs_diff:.6f} "
        f"degrees, exceeding tolerance {atol}"
    )
    return max_abs_diff


def main(source: str = "synthetic", n_per_region: int = 750, refresh_cache: bool = False) -> None:
    output_path = model_output_path()

    print(f"=== 1. Generating geo-tagged dataset (source={source}) ===")
    sequences, coordinates = generate_data(
        seed=SEED, n_per_region=n_per_region, source=source, refresh_cache=refresh_cache
    )
    if source == "synthetic":
        print(f"Generated {len(sequences)} sequences across {len(REGION_NAMES)} regions "
              f"({len(sequences) // len(REGION_NAMES)} per region).")
    else:
        print(f"Fetched {len(sequences)} real geo-tagged sequences from NCBI.")

    print("\n=== 2. Quality control ===")
    sequences, coordinates, qc_report = train_mod.run_qc(sequences, coordinates)
    print(f"QC report: {qc_report}")

    print("\n=== 3. Featurizing via kmer.kmer_vector (k=3, 64-dim, L1-normalized) ===")
    X = featurize(sequences)
    y = np.array(coordinates, dtype=np.float64)
    print(f"Feature matrix shape: {X.shape}, dtype={X.dtype}; target shape: {y.shape}")

    print("\n=== 4. Train/test split + RandomForestRegressor multi-output fit ===")
    reg, metrics = train_model(X, y, seed=SEED)
    print(f"Train MAE: lat={metrics['train_mae_lat_deg']:.4f} deg, lon={metrics['train_mae_lon_deg']:.4f} deg")
    print(f"Test MAE:  lat={metrics['test_mae_lat_deg']:.4f} deg, lon={metrics['test_mae_lon_deg']:.4f} deg")
    print(f"Test mean haversine error: {metrics['test_mean_error_km']:.1f} km "
          f"(mean-coordinate baseline: {metrics['baseline_mean_error_km']:.1f} km)")

    print("\n=== 5. Exporting to ONNX ===")
    export_onnx(reg, output_path)

    print("\n=== 6. Validating exported ONNX model against sklearn ===")
    validate_onnx(reg, metrics["X_test"], output_path)

    size_bytes = output_path.stat().st_size
    assert size_bytes > 0, "exported ONNX model file is empty"
    print(f"\nWrote ONNX model to: {output_path}")
    print(f"Final model size: {size_bytes} bytes")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the tree provenance regressor (Path B).")
    parser.add_argument(
        "--data-source", choices=["synthetic", "ncbi"], default="synthetic",
        help="'synthetic' (default): generated in-process. 'ncbi': real geo-tagged "
             "sequences fetched from NCBI GenBank (requires NCBI_EMAIL env var).",
    )
    parser.add_argument(
        "--n-per-region", type=int, default=750,
        help="Synthetic: exact sequences per region. NCBI: per-species fetch cap.",
    )
    parser.add_argument(
        "--refresh-cache", action="store_true",
        help="NCBI only: force re-fetch instead of reusing cached raw records.",
    )
    args = parser.parse_args()
    main(source=args.data_source, n_per_region=args.n_per_region, refresh_cache=args.refresh_cache)
