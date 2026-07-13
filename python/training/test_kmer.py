"""Python <-> Kotlin feature-parity test for k-mer extraction.

Asserts that `kmer.kmer_vector` produces the exact same golden vector, for
the same input, as `KmerFeatureExtractorTest.kt`'s
`golden vector for ACGACG k=3` test on the Kotlin side. If these two
disagree, the trained ONNX model (trained on Python-produced features) is
not valid for the Kotlin inference path that will actually feed it
features at runtime — see kmer.py's module docstring.
"""

from __future__ import annotations

import numpy as np
import pytest

from kmer import kmer_labels, kmer_vector

K = 3
FEATURE_DIM = 4**K


def _golden_vector() -> np.ndarray:
    """Hand-derived golden vector for "ACGACG" at k=3 (mirrors the Kotlin test):

    Sequence: A C G A C G (length 6), sliding windows at i=0..3:
        i=0: ACG
        i=1: CGA
        i=2: GAC
        i=3: ACG
    Raw counts: ACG=2, CGA=1, GAC=1 (sum=4).
    L1-normalized: ACG=0.5, CGA=0.25, GAC=0.25, everything else 0.

    Lexicographic (A<C<G<T) index of a k-mer is its base-4 value with
    A=0, C=1, G=2, T=3:
        ACG -> 0*16 + 1*4 + 2*1 = 6
        CGA -> 1*16 + 2*4 + 0*1 = 24
        GAC -> 2*16 + 0*4 + 1*1 = 33
    """
    expected = np.zeros(FEATURE_DIM, dtype=np.float32)
    expected[6] = 0.5  # ACG
    expected[24] = 0.25  # CGA
    expected[33] = 0.25  # GAC
    return expected


def test_golden_vector_matches_kotlin_ACGACG_k3():
    expected = _golden_vector()
    actual = kmer_vector("ACGACG", k=K)

    assert actual.dtype == np.float32
    assert actual.shape == (FEATURE_DIM,)
    np.testing.assert_array_equal(actual, expected)


def test_kmer_labels_are_lexicographic_ACGT_order():
    labels = kmer_labels(K)
    assert labels[0] == "AAA"
    assert labels[1] == "AAC"
    assert labels[-1] == "TTT"
    assert labels[6] == "ACG"
    assert labels[24] == "CGA"
    assert labels[33] == "GAC"
    assert len(labels) == FEATURE_DIM


def test_sliding_window_skips_windows_with_non_acgt_chars():
    # "ACGNTTT": ACG valid, CGN/GNT/NTT skipped, TTT valid.
    vector = kmer_vector("ACGNTTT", k=K)
    labels = kmer_labels(K)
    assert vector[labels.index("ACG")] == pytest.approx(0.5)
    assert vector[labels.index("TTT")] == pytest.approx(0.5)
    assert vector.sum() == pytest.approx(1.0)


def test_sequence_shorter_than_k_is_all_zero():
    vector = kmer_vector("AC", k=K)
    assert np.all(vector == 0.0)


def test_empty_sequence_is_all_zero():
    vector = kmer_vector("", k=K)
    assert vector.shape == (FEATURE_DIM,)
    assert np.all(vector == 0.0)


def test_all_n_sequence_is_all_zero():
    vector = kmer_vector("NNNNNN", k=K)
    assert np.all(vector == 0.0)


def test_output_is_l1_normalized_lowercase_input_uppercased():
    vector = kmer_vector("acgtacgtacgt", k=K)
    assert vector.sum() == pytest.approx(1.0)
