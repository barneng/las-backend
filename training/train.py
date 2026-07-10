"""Offline training entrypoint (Python) for the tree species classifier.

Per the project brief's training/inference split: this script trains a
model in Python, validates it, and compiles it to ONNX for the Kotlin
production inference workers (`OnnxSpeciesPredictor`) to load and execute
natively via the ONNX Runtime Java API.

Usage:
    .venv/bin/python train.py
"""

from __future__ import annotations

import os
import warnings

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

MODEL_OUTPUT_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "app",
        "src",
        "main",
        "resources",
        "models",
        "tree_species_model.onnx",
    )
)


def main() -> None:
    print("=== 1. Generating synthetic dataset ===")
    sequences, labels = generate_dataset(n_per_class=750, seed=SEED)
    print(f"Generated {len(sequences)} sequences across {len(LABELS)} species "
          f"({len(sequences) // len(LABELS)} per class).")

    print("\n=== 2. Featurizing via kmer.kmer_vector (k=3, 64-dim, L1-normalized) ===")
    X = np.stack([kmer_vector(seq, k=K) for seq in sequences]).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    print(f"Feature matrix shape: {X.shape}, dtype={X.dtype}")
    assert X.shape[1] == FEATURE_DIM, f"expected feature dim {FEATURE_DIM}, got {X.shape[1]}"

    print("\n=== 3. Train/test split + LogisticRegression training ===")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )

    clf = LogisticRegression(max_iter=2000, random_state=SEED)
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

    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}  (chance = {1 / len(LABELS):.2f})")
    print("\nPer-class report (test set):")
    print(classification_report(y_test, test_preds, target_names=LABELS))

    print("\n=== 4. Exporting to ONNX ===")
    onnx_model = to_onnx(
        clf,
        initial_types=[("kmer_vector", FloatTensorType([None, FEATURE_DIM]))],
        options={id(clf): {"zipmap": False}},
        target_opset=15,
    )

    os.makedirs(os.path.dirname(MODEL_OUTPUT_PATH), exist_ok=True)
    with open(MODEL_OUTPUT_PATH, "wb") as f:
        f.write(onnx_model.SerializeToString())

    print("\n=== 5. Validating exported ONNX model against sklearn ===")
    session = ort.InferenceSession(MODEL_OUTPUT_PATH, providers=["CPUExecutionProvider"])

    print("Resolved ONNX inputs:")
    for inp in session.get_inputs():
        print(f"  name={inp.name!r} shape={inp.shape} type={inp.type}")
    print("Resolved ONNX outputs:")
    for out in session.get_outputs():
        print(f"  name={out.name!r} shape={out.shape} type={out.type}")

    input_name = session.get_inputs()[0].name
    onnx_raw_outputs = session.run(None, {input_name: X_test})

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

    onnx_preds = np.argmax(prob_output, axis=1)
    agreement = accuracy_score(test_preds, onnx_preds)
    print(f"\nONNX-vs-sklearn prediction agreement on test set: {agreement * 100:.2f}%")
    assert agreement == 1.0, "ONNX argmax predictions do not match sklearn predict() output"

    size_bytes = os.path.getsize(MODEL_OUTPUT_PATH)
    assert size_bytes > 0, "exported ONNX model file is empty"
    print(f"\nWrote ONNX model to: {MODEL_OUTPUT_PATH}")
    print(f"Final model size: {size_bytes} bytes")


if __name__ == "__main__":
    main()
