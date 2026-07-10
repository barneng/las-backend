# Training (Python, offline)

This directory is the **Python offline training phase** described in the
project brief: models are developed offline against representative data
and compiled to ONNX for the Kotlin production inference workers to load
and execute natively via the ONNX Runtime Java API. It is intentionally
kept separate from the Kotlin production code under `app/` — no Python
code ships to production, only the resulting `.onnx` artifact.

Currently this trains **Path A: Species Identification** (categorical
classification), using synthetic data as a stand-in for real curated
FASTA/FASTQ genomic sequences (chloroplast/nuclear marker regions).

## Setup

```bash
cd training
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Verified against Python 3.9 with scikit-learn 1.6.1, skl2onnx 1.20.0,
onnx 1.19.1, onnxruntime 1.19.2, and numpy 2.0.2 (see `requirements.txt`
for exact pins).

## Run

```bash
.venv/bin/python train.py
```

This will:

1. Generate a synthetic labeled dataset (`synth_data.py`), deterministic
   given a fixed seed.
2. Featurize every sequence with `kmer.py` (see below) into a 64-dim
   `float32` vector.
3. Train/test split (stratified) and fit a `LogisticRegression` classifier.
   Print train/test accuracy and a per-class report.
4. Export the trained model to ONNX via `skl2onnx`, with `zipmap=False`
   so the graph exposes plain int64 label + float32 probability tensors
   (rather than a list-of-dicts `ZipMap` output, which the Kotlin/JVM
   ONNX Runtime bindings don't consume as conveniently).
5. Validate the exported ONNX model: reload it with
   `onnxruntime.InferenceSession`, run the held-out test set through it,
   and assert the ONNX probability-argmax predictions match sklearn's
   `predict()` exactly.
6. Overwrite `../app/src/main/resources/models/tree_species_model.onnx`
   with the newly trained model and print its final byte size.

## Model signature

- **Input**: `kmer_vector`, `float32`, shape `[batch, 64]`.
- **Outputs** (order not guaranteed by skl2onnx — `train.py` selects the
  probability output structurally, by shape/dtype, rather than by a
  hard-coded index):
  - `label`: `int64`, shape `[batch]` — the sklearn-style argmax class index.
  - `probabilities`: `float32`, shape `[batch, 4]` — per-class probabilities.

## Label order

Class index → species name, matching
`OnnxSpeciesPredictor.DEFAULT_LABELS` in
`app/src/main/kotlin/com/las/backend/app/inference/OnnxSpeciesPredictor.kt`
**exactly**:

| Index | Species            |
|-------|---------------------|
| 0     | Quercus robur        |
| 1     | Pinus sylvestris     |
| 2     | Fagus sylvatica      |
| 3     | Betula pendula       |

`synth_data.SPECIES_NAMES` is defined in this same order and is the
source of truth for `LABELS` in `train.py`.

## Feature-parity contract with `KmerFeatureExtractor.kt`

`kmer.py` is the single source of truth for featurization on the Python
side, and it is written to replicate
`app/src/main/kotlin/com/las/backend/app/pipeline/KmerFeatureExtractor.kt`
bit-for-bit:

- `k = 3` → feature dimension `4^3 = 64`.
- K-mers enumerated in lexicographic order over `A < C < G < T`
  (`AAA, AAC, AAG, AAT, ACA, ..., TTT`), equivalent to Kotlin's
  `generateKmers` (which flatMaps bases in `[A, C, G, T]` order) and to
  `itertools.product("ACGT", repeat=k)`.
- Sliding window of size `k`, step 1, over the sequence. Any window
  containing a non-ACGT character (e.g. `'N'`, which upstream QC maps
  unknown bases to) is **skipped** — it does not increment any bucket.
- The resulting count vector is **L1-normalized** (divided by its sum),
  guarding divide-by-zero: an all-zero vector (sequence shorter than `k`,
  or no valid ACGT window) stays all-zero.
- Output dtype `float32`.

**The Python side conforms to the Kotlin implementation, not the other
way around** — do not change `kmer.py`'s semantics without re-verifying
against `KmerFeatureExtractor.kt`.

## Synthetic data

Real curated FASTA/FASTQ genomic data (with confirmed species labels) is
not yet available to this pipeline, so `synth_data.py` generates a
stand-in dataset: each species draws sequences from a slightly tilted
per-species nucleotide composition (deliberately close to uniform, so
the classes are learnable but not trivially separable) plus occasional
species-specific short motifs injected at random positions. Generation is
deterministic given a seed. When real reference sequences become
available, swap `synth_data.generate_dataset()` for a loader over the
real corpus — `kmer.py` and the rest of `train.py` do not need to change.
