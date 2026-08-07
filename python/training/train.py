"""Offline training entrypoint (Python) for the tree species classifier.

Per the project brief's training/inference split: this script trains a
model in Python, validates it, and compiles it to ONNX for the Kotlin
production inference workers (`OnnxSpeciesPredictor`) to load and execute
natively via the ONNX Runtime Java API.

The pipeline is expressed as discrete, importable step functions so that
`flow.py` (the Prefect orchestration layer) can wrap each one in a `@task`
without duplicating logic. Running this file directly (`python train.py`)
still executes the full pipeline exactly as before, via `main()`.

Usage:
    .venv/bin/python train.py
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from kmer import kmer_vector
from synth_data import SPECIES_NAMES, generate_dataset

SEED = 42
K = 3
FEATURE_DIM = 4**K

# Must match OnnxSpeciesPredictor.DEFAULT_LABELS index order exactly.
LABELS = SPECIES_NAMES

# Lenient QC thresholds: the synthetic dataset (synth_data.py) generates
# sequences of length 200-600 that are already essentially all-ACGT, so
# these are guardrails against pathological inputs rather than tuned
# filters — they should pass nearly everything synthetic while still
# rejecting genuinely unusable sequences (e.g. empty/near-empty reads, or
# reads that are mostly ambiguous/non-ACGT bases).
MIN_SEQUENCE_LENGTH = 50
MAX_NON_ACGT_FRACTION = 0.05


def _repo_root() -> Path:
    """Resolves the repository root robustly, relative to this file's own
    location (NOT the current working directory), so the pipeline behaves
    identically regardless of where it is invoked from.

    This file lives at <repo_root>/python/training/train.py, so walking up
    two parents from this file gives the repo root.
    """
    return Path(__file__).resolve().parents[2]


def model_output_path() -> Path:
    """Path to the ONNX model consumed by the Kotlin inference worker.

    NOTE: this used to point at the now-deleted `app/` module
    (`../app/src/main/resources/models/tree_species_model.onnx`). The
    multi-module refactor moved the JVM inference code to
    `jvm/inference/`, so the model now lives under
    `jvm/inference/src/main/resources/models/`.
    """
    return (
        _repo_root()
        / "jvm"
        / "inference"
        / "src"
        / "main"
        / "resources"
        / "models"
        / "tree_species_model.onnx"
    )


# Retained for backwards compatibility with anything importing the old
# module-level constant; resolved once at import time (still robust, since
# model_output_path() itself does not depend on CWD).
MODEL_OUTPUT_PATH = str(model_output_path())


def generate_data(
    seed: int = SEED,
    n_per_class: int = 750,
    source: str = "synthetic",
    refresh_cache: bool = False,
) -> tuple[list[str], list[int]]:
    """Step 1: obtain the labeled dataset.

    `source="synthetic"` (default): generates a deterministic synthetic
    dataset via `synth_data.generate_dataset` — `n_per_class` sequences per
    species, exactly.

    `source="ncbi"`: fetches real sequences from NCBI GenBank via
    `ncbi_source.fetch_species_dataset` — `n_per_class` is used as a
    per-species *cap*, not an exact count (real availability varies by
    species/marker gene and is usually far below the synthetic default of
    750). `seed` is ignored in this case. `refresh_cache` forces re-fetching
    from NCBI instead of reusing any cached raw records.

    Returns (sequences, labels) — parallel lists; labels are ints 0..3
    matching SPECIES_NAMES / DEFAULT_LABELS order.
    """
    if source == "synthetic":
        return generate_dataset(n_per_class=n_per_class, seed=seed)
    elif source == "ncbi":
        import ncbi_source

        return ncbi_source.fetch_species_dataset(
            max_per_species=n_per_class, refresh_cache=refresh_cache
        )
    else:
        raise ValueError(f"Unknown data source: {source!r} (expected 'synthetic' or 'ncbi')")


def run_qc(
    sequences: list[str],
    labels: list[int],
    min_len: int = MIN_SEQUENCE_LENGTH,
    max_non_acgt_frac: float = MAX_NON_ACGT_FRACTION,
) -> tuple[list[str], list[int], dict[str, Any]]:
    """Step 2 (NEW): quality-control the raw sequences before featurization.

    Discards sequences that are:
      - shorter than `min_len`, or
      - composed of more than `max_non_acgt_frac` non-ACGT characters
        (case-insensitive).

    Returns (clean_sequences, clean_labels, qc_report) where qc_report is a
    small dict summarizing what was kept/dropped and why, suitable for
    logging or inclusion in the published model manifest.
    """
    clean_sequences: list[str] = []
    clean_labels: list[int] = []
    dropped_too_short = 0
    dropped_too_ambiguous = 0

    for seq, label in zip(sequences, labels):
        if len(seq) < min_len:
            dropped_too_short += 1
            continue

        upper = seq.upper()
        non_acgt = sum(1 for c in upper if c not in ("A", "C", "G", "T"))
        non_acgt_frac = non_acgt / len(upper) if upper else 1.0
        if non_acgt_frac > max_non_acgt_frac:
            dropped_too_ambiguous += 1
            continue

        clean_sequences.append(seq)
        clean_labels.append(label)

    qc_report: dict[str, Any] = {
        "input_count": len(sequences),
        "kept_count": len(clean_sequences),
        "dropped_count": len(sequences) - len(clean_sequences),
        "dropped_too_short": dropped_too_short,
        "dropped_too_ambiguous": dropped_too_ambiguous,
        "min_len": min_len,
        "max_non_acgt_frac": max_non_acgt_frac,
    }
    return clean_sequences, clean_labels, qc_report


def featurize(sequences: list[str]) -> np.ndarray:
    """Step 3: featurize every sequence via kmer.kmer_vector (k=3, 64-dim,
    L1-normalized), unchanged from the Kotlin-parity contract.
    """
    X = np.stack([kmer_vector(seq, k=K) for seq in sequences]).astype(np.float32)
    assert X.shape[1] == FEATURE_DIM, f"expected feature dim {FEATURE_DIM}, got {X.shape[1]}"
    return X


def train_model(
    X: np.ndarray, y: np.ndarray, seed: int = SEED
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Step 4: train/test split (stratified) + LogisticRegression fit.

    Returns (clf, metrics) where metrics contains train/test accuracy and a
    per-class classification report (as a dict, via
    `classification_report(..., output_dict=True)`).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    clf = LogisticRegression(max_iter=2000, random_state=seed)
    # The 64-dim k-mer frequency vector is L1-normalized (its entries always
    # sum to 1), which makes the feature matrix rank-deficient by
    # construction. scipy's lbfgs line search probes trial steps against this
    # collinearity that transiently overflow/divide-by-zero in intermediate
    # matmuls (during fit, and in the decision-function matmuls predict()
    # reuses) before settling on a finite optimum. We verified separately
    # that the converged coefficients and predict_proba outputs are all
    # finite/well-formed (no NaN/Inf), and the ONNX-vs-sklearn agreement
    # check below re-confirms it end to end — so we suppress the transient
    # noise here rather than let it obscure real output.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        clf.fit(X_train, y_train)
        train_preds = clf.predict(X_train)
        test_preds = clf.predict(X_test)
    train_acc = accuracy_score(y_train, train_preds)
    test_acc = accuracy_score(y_test, test_preds)
    report_dict = classification_report(
        y_test, test_preds, target_names=LABELS, output_dict=True
    )

    metrics: dict[str, Any] = {
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
        "chance_accuracy": 1.0 / len(LABELS),
        "classification_report": report_dict,
        "X_test": X_test,
        "y_test": y_test,
        "test_preds": test_preds,
    }
    return clf, metrics


def export_onnx(clf: LogisticRegression, output_path: Path | str) -> None:
    """Step 5: compile the trained sklearn model to ONNX and write it to
    `output_path`, creating parent directories as needed.
    """
    onnx_model = to_onnx(
        clf,
        initial_types=[("kmer_vector", FloatTensorType([None, FEATURE_DIM]))],
        options={id(clf): {"zipmap": False}},
        target_opset=15,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(onnx_model.SerializeToString())


def validate_onnx(
    clf: LogisticRegression, X_sample: np.ndarray, onnx_path: Path | str
) -> float:
    """Step 6: reload the exported ONNX model and confirm its argmax
    predictions agree with sklearn's `predict()` on `X_sample`.

    Returns the agreement fraction (1.0 == perfect agreement) and raises an
    AssertionError if agreement is not exact, matching the original script's
    validation behavior.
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
    onnx_raw_outputs = session.run(None, {input_name: X_sample})

    # zipmap=False on a LogisticRegression yields two outputs: an int64
    # label tensor and a float32 [N, num_classes] probability matrix. Select
    # the probability output structurally (2D float array) rather than by a
    # hard-coded index, since output ordering is an implementation detail of
    # skl2onnx.
    prob_output = None
    for out_info, out_value in zip(session.get_outputs(), onnx_raw_outputs):
        arr = np.asarray(out_value)
        if arr.ndim == 2 and arr.dtype == np.float32:
            prob_output = arr
            break
    if prob_output is None:
        raise RuntimeError(
            "Could not locate a 2D float32 probability output among ONNX outputs; "
            f"got shapes/dtypes: {[(np.asarray(o).shape, np.asarray(o).dtype) for o in onnx_raw_outputs]}"
        )

    sklearn_preds = clf.predict(X_sample)
    onnx_preds = np.argmax(prob_output, axis=1)
    agreement = accuracy_score(sklearn_preds, onnx_preds)
    print(f"\nONNX-vs-sklearn prediction agreement on test set: {agreement * 100:.2f}%")
    assert agreement == 1.0, "ONNX argmax predictions do not match sklearn predict() output"
    return float(agreement)


def main(source: str = "synthetic", n_per_class: int = 750, refresh_cache: bool = False) -> None:
    output_path = model_output_path()

    print(f"=== 1. Generating dataset (source={source}) ===")
    sequences, labels = generate_data(
        seed=SEED, n_per_class=n_per_class, source=source, refresh_cache=refresh_cache
    )
    print(f"Generated {len(sequences)} sequences across {len(LABELS)} species "
          f"({len(sequences) // len(LABELS)} per class).")

    print("\n=== 2. Quality control ===")
    sequences, labels, qc_report = run_qc(sequences, labels)
    print(f"QC report: {qc_report}")

    print("\n=== 3. Featurizing via kmer.kmer_vector (k=3, 64-dim, L1-normalized) ===")
    X = featurize(sequences)
    y = np.array(labels, dtype=np.int64)
    print(f"Feature matrix shape: {X.shape}, dtype={X.dtype}")

    print("\n=== 4. Train/test split + LogisticRegression training ===")
    clf, metrics = train_model(X, y, seed=SEED)
    print(f"Train accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test accuracy:  {metrics['test_accuracy']:.4f}  (chance = {metrics['chance_accuracy']:.2f})")
    print("\nPer-class report (test set):")
    print(classification_report(metrics["y_test"], metrics["test_preds"], target_names=LABELS))

    print("\n=== 5. Exporting to ONNX ===")
    export_onnx(clf, output_path)

    print("\n=== 6. Validating exported ONNX model against sklearn ===")
    validate_onnx(clf, metrics["X_test"], output_path)

    size_bytes = output_path.stat().st_size
    assert size_bytes > 0, "exported ONNX model file is empty"
    print(f"\nWrote ONNX model to: {output_path}")
    print(f"Final model size: {size_bytes} bytes")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the tree species classifier (Path A).")
    parser.add_argument(
        "--data-source", choices=["synthetic", "ncbi"], default="synthetic",
        help="'synthetic' (default): generated in-process. 'ncbi': real sequences "
             "fetched from NCBI GenBank (requires NCBI_EMAIL env var).",
    )
    parser.add_argument(
        "--n-per-class", type=int, default=750,
        help="Synthetic: exact sequences per species. NCBI: per-species fetch cap.",
    )
    parser.add_argument(
        "--refresh-cache", action="store_true",
        help="NCBI only: force re-fetch instead of reusing cached raw records.",
    )
    args = parser.parse_args()
    main(source=args.data_source, n_per_class=args.n_per_class, refresh_cache=args.refresh_cache)
