"""Prefect-orchestrated training pipeline for Path B (Geographic Provenance).

Mirrors `flow.py`'s structure exactly: wraps the offline training code
(`train_spatial.py`, `kmer.py`, `synth_geo_data.py`) in a Prefect flow to
prove the training -> inference lifecycle end-to-end for the provenance
regressor, gated on the same k-mer feature-parity check as Path A (the
featurization contract is shared), and only then publishes the model (+ a
manifest) to the path the Kotlin inference worker (`OnnxSpatialPredictor`)
actually loads from.

Usage:
    .venv/bin/python flow_spatial.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from prefect import flow, get_run_logger, task

import train as train_mod
import train_spatial as train_spatial_mod
from kmer import kmer_vector
from synth_geo_data import REGION_CENTERS, REGION_NAMES

THIS_DIR = Path(__file__).resolve().parent


@task(name="generate")
def generate_task(
    seed: int, n_per_region: int, data_source: str = "synthetic", refresh_cache: bool = False
) -> dict[str, Any]:
    logger = get_run_logger()
    sequences, coordinates = train_spatial_mod.generate_data(
        seed=seed, n_per_region=n_per_region, source=data_source, refresh_cache=refresh_cache
    )
    if data_source == "synthetic":
        logger.info(
            "Generated %d sequences across %d provenance regions (%d per region).",
            len(sequences),
            len(REGION_NAMES),
            len(sequences) // len(REGION_NAMES),
        )
    else:
        logger.info("Fetched %d real geo-tagged sequences from NCBI.", len(sequences))
    return {"sequences": sequences, "coordinates": coordinates}


@task(name="qc")
def qc_task(sequences: list[str], coordinates: list[tuple[float, float]]) -> dict[str, Any]:
    logger = get_run_logger()
    # train_mod.run_qc only zips/filters by index, so it's label-type-agnostic —
    # works unchanged for (lat, lon) tuples, not just species indices.
    clean_sequences, clean_coordinates, qc_report = train_mod.run_qc(sequences, coordinates)
    logger.info("QC report: %s", qc_report)
    if qc_report["kept_count"] == 0:
        raise RuntimeError("QC discarded every sequence — nothing left to train on.")
    return {
        "sequences": clean_sequences,
        "coordinates": clean_coordinates,
        "qc_report": qc_report,
    }


@task(name="featurize")
def featurize_task(sequences: list[str], coordinates: list[tuple[float, float]]) -> dict[str, Any]:
    logger = get_run_logger()
    X = train_spatial_mod.featurize(sequences)
    y = np.array(coordinates, dtype=np.float64)
    logger.info("Feature matrix shape: %s, dtype=%s; target shape: %s", X.shape, X.dtype, y.shape)
    return {"X": X, "y": y}


@task(name="train")
def train_task(X: np.ndarray, y: np.ndarray, seed: int) -> dict[str, Any]:
    logger = get_run_logger()
    reg, metrics = train_spatial_mod.train_model(X, y, seed=seed)
    logger.info(
        "Test MAE: lat=%.4f deg, lon=%.4f deg | mean haversine error: %.1f km (baseline %.1f km)",
        metrics["test_mae_lat_deg"],
        metrics["test_mae_lon_deg"],
        metrics["test_mean_error_km"],
        metrics["baseline_mean_error_km"],
    )
    return {"reg": reg, "metrics": metrics}


@task(name="export")
def export_task(reg, output_path: Path) -> Path:
    logger = get_run_logger()
    train_spatial_mod.export_onnx(reg, output_path)
    logger.info("Exported ONNX model to %s", output_path)
    return output_path


@task(name="parity_validate")
def parity_validate_task(reg, X_sample: np.ndarray, onnx_path: Path) -> dict[str, Any]:
    """Guards that Python/Kotlin k-mer feature parity holds, AND that the
    exported ONNX regressor agrees with sklearn, before anything is
    published. Fails the flow (raises) if either check fails:

      1. The golden-vector check: "ACGACG" at k=3 must produce all zeros
         except idx6=0.5, idx24=0.25, idx33=0.25 (shared with Path A's gate
         — the featurization contract is identical across both paths).
      2. The full `pytest test_kmer.py` suite, run as a subprocess.
      3. ONNX-vs-sklearn max absolute difference (via train_spatial.validate_onnx).
    """
    logger = get_run_logger()

    # 1. Golden-vector parity check (inline, fast, no subprocess).
    expected = np.zeros(64, dtype=np.float32)
    expected[6] = 0.5  # ACG
    expected[24] = 0.25  # CGA
    expected[33] = 0.25  # GAC
    actual = kmer_vector("ACGACG", k=3)
    if actual.dtype != np.float32 or actual.shape != (64,) or not np.array_equal(actual, expected):
        raise AssertionError(
            "Golden-vector k-mer parity check FAILED: kmer_vector('ACGACG', k=3) "
            f"produced {actual!r}, expected {expected!r}. Python/Kotlin feature "
            "parity is broken — refusing to publish."
        )
    logger.info("Golden-vector parity check passed (ACGACG, k=3).")

    # 2. Full pytest suite for kmer.py.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "test_kmer.py", "-v"],
        cwd=str(THIS_DIR),
        capture_output=True,
        text=True,
    )
    logger.info("pytest test_kmer.py stdout:\n%s", result.stdout)
    if result.stderr:
        logger.info("pytest test_kmer.py stderr:\n%s", result.stderr)
    if result.returncode != 0:
        raise AssertionError(
            f"pytest test_kmer.py FAILED (returncode={result.returncode}) — "
            "Python/Kotlin feature parity is not verified. Refusing to publish.\n"
            f"{result.stdout}\n{result.stderr}"
        )
    logger.info("pytest test_kmer.py passed.")

    # 3. ONNX-vs-sklearn max absolute difference on the held-out test set.
    max_abs_diff = train_spatial_mod.validate_onnx(reg, X_sample, onnx_path)
    logger.info("ONNX-vs-sklearn max absolute difference: %.6f degrees", max_abs_diff)

    return {
        "golden_vector_ok": True,
        "pytest_returncode": result.returncode,
        "pytest_stdout": result.stdout,
        "onnx_max_abs_diff_deg": max_abs_diff,
    }


@task(name="publish")
def publish_task(
    onnx_path: Path,
    metrics: dict[str, Any],
    seed: int,
    n_per_region: int,
    qc_report: dict[str, Any],
    parity_result: dict[str, Any],
    data_source: str = "synthetic",
) -> dict[str, Any]:
    """Ensures the model is at the jvm/inference path (it already is, since
    export_task wrote it there) and writes a sibling
    `provenance_model_manifest.json` describing the published artifact.
    """
    logger = get_run_logger()

    onnx_path = Path(onnx_path)
    if not onnx_path.exists():
        raise RuntimeError(f"Expected published model at {onnx_path}, but it does not exist.")

    onnx_bytes = onnx_path.read_bytes()
    sha256 = hashlib.sha256(onnx_bytes).hexdigest()

    manifest = {
        "model_filename": onnx_path.name,
        "sha256": sha256,
        "train_mae_lat_deg": metrics["train_mae_lat_deg"],
        "train_mae_lon_deg": metrics["train_mae_lon_deg"],
        "test_mae_lat_deg": metrics["test_mae_lat_deg"],
        "test_mae_lon_deg": metrics["test_mae_lon_deg"],
        "test_mean_error_km": metrics["test_mean_error_km"],
        "baseline_mean_error_km": metrics["baseline_mean_error_km"],
        "feature_dim": train_spatial_mod.FEATURE_DIM,
        "k": train_spatial_mod.K,
        "n_per_region": n_per_region,
        "seed": seed,
        "qc_report": qc_report,
        "parity": {
            "golden_vector_ok": parity_result["golden_vector_ok"],
            "pytest_returncode": parity_result["pytest_returncode"],
            "onnx_max_abs_diff_deg": parity_result["onnx_max_abs_diff_deg"],
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if data_source == "synthetic":
        # Fixed named micro-regions only exist for the synthetic generator —
        # real NCBI-sourced coordinates aren't clustered into named regions.
        manifest["region_names"] = REGION_NAMES
        manifest["region_centers"] = REGION_CENTERS
    else:
        import ncbi_source

        manifest["data_provenance"] = {
            "source": data_source,
            "marker_genes": list(ncbi_source.MARKER_GENES.keys()),
            "species_queried": list(ncbi_source.SPECIES_NAMES),
            "sample_count": qc_report["input_count"],
            "fetched_at": manifest["timestamp"],
            "note": (
                "Coordinates are real /lat_lon collection sites from NCBI GenBank "
                "records, not a curated regional survey. Coverage is sparse and "
                "geographically uneven — spans the UK, continental Europe, and "
                "some points within Poland, alongside North America and Asia — "
                "so it is a genuine improvement over synthetic data but not yet a "
                "substitute for the dedicated Polish/European provenance data "
                "being sourced separately."
            ),
        }

    manifest_path = onnx_path.parent / "provenance_model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    logger.info("Wrote manifest to %s", manifest_path)
    logger.info("Manifest contents: %s", json.dumps(manifest, indent=2))

    return manifest


@flow(name="tree-provenance-training-pipeline")
def train_pipeline(
    seed: int = train_spatial_mod.SEED,
    n_per_region: int = 750,
    data_source: str = "synthetic",
    refresh_cache: bool = False,
) -> dict[str, Any]:
    """Orchestrates the full training -> inference lifecycle:

        generate -> qc -> featurize -> train -> export -> parity_validate -> publish

    `parity_validate` acts as a hard gate: if Python/Kotlin k-mer feature
    parity does not hold, or the exported ONNX regressor diverges from
    sklearn beyond tolerance, the flow raises and `publish` never runs — the
    currently-deployed model under jvm/inference is left untouched.

    `data_source="ncbi"` fetches real geo-tagged sequences from NCBI GenBank
    instead of generating synthetic data (requires the `NCBI_EMAIL` env var
    — see `ncbi_source.py`); `refresh_cache` forces re-fetching instead of
    reusing cached raw records.

    Returns the manifest dict written by the `publish` task.
    """
    logger = get_run_logger()
    logger.info(
        "Starting tree-provenance-training-pipeline (seed=%d, n_per_region=%d, data_source=%s)",
        seed, n_per_region, data_source,
    )

    generated = generate_task(
        seed=seed, n_per_region=n_per_region, data_source=data_source, refresh_cache=refresh_cache
    )
    qcd = qc_task(generated["sequences"], generated["coordinates"])
    featurized = featurize_task(qcd["sequences"], qcd["coordinates"])
    trained = train_task(featurized["X"], featurized["y"], seed=seed)

    output_path = train_spatial_mod.model_output_path()
    export_task(trained["reg"], output_path)

    parity_result = parity_validate_task(
        trained["reg"], trained["metrics"]["X_test"], output_path
    )

    manifest = publish_task(
        onnx_path=output_path,
        metrics=trained["metrics"],
        seed=seed,
        n_per_region=n_per_region,
        qc_report=qcd["qc_report"],
        parity_result=parity_result,
        data_source=data_source,
    )

    logger.info("Pipeline complete. Published model + manifest to %s", output_path.parent)
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Prefect-orchestrated provenance training pipeline.")
    parser.add_argument("--data-source", choices=["synthetic", "ncbi"], default="synthetic")
    parser.add_argument("--n-per-region", type=int, default=750)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    result_manifest = train_pipeline(
        n_per_region=args.n_per_region, data_source=args.data_source, refresh_cache=args.refresh_cache
    )
    print("\n=== Final manifest ===")
    print(json.dumps(result_manifest, indent=2))
