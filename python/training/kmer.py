"""K-mer feature extraction — the single source of truth for featurization
on the Python (offline training) side.

This module MUST replicate `KmerFeatureExtractor.kt`
(jvm/pipeline/src/main/kotlin/com/las/backend/pipeline/KmerFeatureExtractor.kt)
exactly, since the trained ONNX model is only valid if the features it was
trained on match the features the Kotlin inference path produces at
runtime. Do NOT change the semantics here without also updating (and
re-verifying against) the Kotlin implementation — the Python side conforms
to Kotlin, not the other way around.

Contract mirrored from the Kotlin implementation:
  - k = 3, so the feature dimension is 4^3 = 64.
  - k-mers are enumerated in lexicographic order over A, C, G, T
    (AAA, AAC, AAG, AAT, ACA, ... TTT), equivalent to Kotlin's
    `generateKmers`, which flatMaps prefixes over bases in [A, C, G, T]
    order — the same order `itertools.product("ACGT", repeat=k)` yields.
  - A sliding window of size k, step 1, is swept over the (uppercased)
    sequence. Any window containing a character outside A/C/G/T (e.g. the
    'N' that upstream QC maps unknown bases to) is skipped entirely — it
    does not contribute to any bucket's count.
  - The resulting count vector is L1-normalized (divided by its sum),
    guarding divide-by-zero: an all-zero vector (e.g. a sequence shorter
    than k, or a sequence with no valid ACGT window) stays all-zero.
  - Output dtype is float32.
"""

from __future__ import annotations

import itertools

import numpy as np

_labels_cache: dict[int, list[str]] = {}
_index_cache: dict[int, dict[str, int]] = {}


def kmer_labels(k: int = 3) -> list[str]:
    """Returns the 4^k k-mer strings in lexicographic A<C<G<T order.

    Equivalent to Kotlin's `generateKmers(k)`, e.g. for k=3:
    AAA, AAC, AAG, AAT, ACA, ..., TTT.
    """
    if k not in _labels_cache:
        _labels_cache[k] = ["".join(p) for p in itertools.product("ACGT", repeat=k)]
    return _labels_cache[k]


def _kmer_index(k: int) -> dict[str, int]:
    if k not in _index_cache:
        _index_cache[k] = {kmer: i for i, kmer in enumerate(kmer_labels(k))}
    return _index_cache[k]


def kmer_vector(seq: str, k: int = 3) -> np.ndarray:
    """Computes the fixed-length, L1-normalized k-mer frequency vector for a
    single DNA sequence, matching `KmerFeatureExtractor.extract` exactly.

    Args:
        seq: the raw nucleotide string. Uppercased internally; any
            non-ACGT character (e.g. 'N') simply causes windows that
            contain it to be skipped, matching the Kotlin behavior of
            skipping windows not present in the k-mer index.
        k: k-mer window size (default 3, matching production).

    Returns:
        A float32 numpy array of shape (4^k,).
    """
    index = _kmer_index(k)
    counts = np.zeros(len(index), dtype=np.float32)

    bases = seq.upper()
    # Sliding window, step 1, over [0, len(bases) - k] inclusive — matches
    # Kotlin's `for (i in 0..bases.length - k)` (a no-op range when the
    # sequence is shorter than k).
    for i in range(0, len(bases) - k + 1):
        window = bases[i : i + k]
        idx = index.get(window)
        if idx is None:
            # Window contains a non-ACGT character (e.g. 'N') — skip it.
            continue
        counts[idx] += 1.0

    total = counts.sum()
    if total > 0:
        counts = counts / total

    return counts.astype(np.float32)
