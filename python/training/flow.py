"""Prefect-orchestrated training pipeline.

Wraps the existing offline training code (`train.py`, `kmer.py`,
`synth_data.py`) in a Prefect flow to prove the training -> inference
lifecycle end-to-end: generate synthetic data, QC it, featurize it, train
the classifier, export to ONNX, validate Python/Kotlin feature parity, and
only then publish the model (+ a manifest) to the path the Kotlin inference
worker (`OnnxSpeciesPredictor`) actually loads from.

Usage:
    .venv/bin/python flow.py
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
from kmer import kmer_vector

THIS_DIR = Path(__file__).resolve().parent


@task(name="generate")
def generate_task(
    seed: int, n_per_class: int, data_source: str = "synthetic", refresh_cache: bool = False
) -> dict[str, Any]:
    logger = get_run_logger()
    sequences, labels = train_mod.generate_data(
        seed=seed, n_per_class=n_per_class, source=data_source, refresh_cache=refresh_cache
    )
    logger.info(
        "Generated %d sequences across %d species (%d per class).",
        len(sequences),
        len(train_mod.LABELS),
        len(sequences) // len(train_mod.LABELS),
    )
    return {"sequences": sequences, "labels": labels}


@task(name="qc")
def qc_task(sequences: list[str], labels: list[int]) -> dict[str, Any]:
    logger = get_run_logger()
    clean_sequences, clean_labels, qc_report = train_mod.run_qc(sequences, labels)
    logger.info("QC report: %s", qc_report)
    if qc_report["kept_count"] == 0:
        raise RuntimeError("QC discarded every sequence — nothing left to train on.")
    return {
        "sequences": clean_sequences,
        "labels": clean_labels,
        "qc_report": qc_report,
    }


@task(name="featurize")
def featurize_task(sequences: list[str], labels: list[int]) -> dict[str, Any]:
    logger = get_run_logger()
    X = train_mod.featurize(sequences)
    y = np.array(labels, dtype=np.int64)
    logger.info("Feature matrix shape: %s, dtype=%s", X.shape, X.dtype)
    return {"X": X, "y": y}


@task(name="train")
def train_task(X: np.ndarray, y: np.ndarray, seed: int) -> dict[str, Any]:
    logger = get_run_logger()
    clf, metrics = train_mod.train_model(X, y, seed=seed)
    logger.info(
        "Train accuracy: %.4f | Test accuracy: %.4f (chance = %.2f)",
        metrics["train_accuracy"],
        metrics["test_accuracy"],
        metrics["chance_accuracy"],
    )
    return {"clf": clf, "metrics": metrics}


@task(name="export")
def export_task(clf, output_path: Path) -> Path:
    logger = get_run_logger()
    train_mod.export_onnx(clf, output_path)
    logger.info("Exported ONNX model to %s", output_path)
    return output_path


@task(name="parity_validate")
def parity_validate_task(clf, X_sample: np.ndarray, onnx_path: Path) -> dict[str, Any]:
    """Guards that Python/Kotlin k-mer feature parity holds, AND that the
    exported ONNX model agrees with sklearn, before anything is published.

    Fails the flow (raises) if either check fails:
      1. The golden-vector check: "ACGACG" at k=3 must produce all zeros
         except idx6=0.5, idx24=0.25, idx33=0.25 (mirrors
         KmerFeatureExtractorTest.kt's "golden vector for ACGACG k=3" test).
      2. The full `pytest test_kmer.py` suite, run as a subprocess.
      3. ONNX-vs-sklearn prediction agreement (via train.validate_onnx).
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

    # 3. ONNX-vs-sklearn agreement on the held-out test set.
    agreement = train_mod.validate_onnx(clf, X_sample, onnx_path)
    logger.info("ONNX-vs-sklearn agreement: %.4f", agreement)

    return {
        "golden_vector_ok": True,
        "pytest_returncode": result.returncode,
        "pytest_stdout": result.stdout,
        "onnx_agreement": agreement,
    }


@task(name="publish")
def publish_task(
    onnx_path: Path,
    metrics: dict[str, Any],
    seed: int,
    n_per_class: int,
    qc_report: dict[str, Any],
    parity_result: dict[str, Any],
    data_source: str = "synthetic",
) -> dict[str, Any]:
    """Ensures the model is at the jvm/inference path (it already is, since
    export_task wrote it there) and writes a sibling `model_manifest.json`
    describing the published artifact.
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
        "train_accuracy": metrics["train_accuracy"],
        "test_accuracy": metrics["test_accuracy"],
        "label_order": list(train_mod.LABELS),
        "feature_dim": train_mod.FEATURE_DIM,
        "k": train_mod.K,
        "n_per_class": n_per_class,
        "seed": seed,
        "qc_report": qc_report,
        "parity": {
            "golden_vector_ok": parity_result["golden_vector_ok"],
            "pytest_returncode": parity_result["pytest_returncode"],
            "onnx_agreement": parity_result["onnx_agreement"],
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    if data_source != "synthetic":
        import ncbi_source

        manifest["data_provenance"] = {
            "source": data_source,
            "marker_genes": list(ncbi_source.MARKER_GENES.keys()),
            "species_queried": list(train_mod.LABELS),
            "sample_count": qc_report["input_count"],
            "fetched_at": manifest["timestamp"],
        }

    manifest_path = onnx_path.parent / "model_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    logger.info("Wrote manifest to %s", manifest_path)
    logger.info("Manifest contents: %s", json.dumps(manifest, indent=2))

    return manifest


@flow(name="tree-species-training-pipeline")
def train_pipeline(
    seed: int = train_mod.SEED,
    n_per_class: int = 750,
    data_source: str = "synthetic",
    refresh_cache: bool = False,
) -> dict[str, Any]:
    """Orchestrates the full training -> inference lifecycle:

        generate -> qc -> featurize -> train -> export -> parity_validate -> publish

    `parity_validate` acts as a hard gate: if Python/Kotlin k-mer feature
    parity does not hold (golden-vector check or the pytest suite fails),
    the flow raises and `publish` never runs — the currently-deployed model
    under jvm/inference is left untouched.

    `data_source="ncbi"` fetches real sequences from NCBI GenBank instead of
    generating synthetic data (requires the `NCBI_EMAIL` env var — see
    `ncbi_source.py`); `refresh_cache` forces re-fetching instead of reusing
    cached raw records.

    Returns the manifest dict written by the `publish` task.
    """
    logger = get_run_logger()
    logger.info(
        "Starting tree-species-training-pipeline (seed=%d, n_per_class=%d, data_source=%s)",
        seed, n_per_class, data_source,
    )

    generated = generate_task(
        seed=seed, n_per_class=n_per_class, data_source=data_source, refresh_cache=refresh_cache
    )
    qcd = qc_task(generated["sequences"], generated["labels"])
    featurized = featurize_task(qcd["sequences"], qcd["labels"])
    trained = train_task(featurized["X"], featurized["y"], seed=seed)

    output_path = train_mod.model_output_path()
    export_task(trained["clf"], output_path)

    parity_result = parity_validate_task(
        trained["clf"], trained["metrics"]["X_test"], output_path
    )

    manifest = publish_task(
        onnx_path=output_path,
        metrics=trained["metrics"],
        seed=seed,
        n_per_class=n_per_class,
        qc_report=qcd["qc_report"],
        parity_result=parity_result,
        data_source=data_source,
    )

    logger.info("Pipeline complete. Published model + manifest to %s", output_path.parent)
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the Prefect-orchestrated species training pipeline.")
    parser.add_argument("--data-source", choices=["synthetic", "ncbi"], default="synthetic")
    parser.add_argument("--n-per-class", type=int, default=750)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    result_manifest = train_pipeline(
        n_per_class=args.n_per_class, data_source=args.data_source, refresh_cache=args.refresh_cache
    )
    print("\n=== Final manifest ===")
    print(json.dumps(result_manifest, indent=2))
