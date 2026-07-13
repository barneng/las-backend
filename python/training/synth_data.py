"""Synthetic labeled dataset generator standing in for real FASTA/FASTQ
genomic data (per the project brief's training-phase split: models are
developed offline in Python against representative data and compiled to
ONNX; here we don't yet have a curated real reference dataset, so we
synthesize one with learnable-but-not-trivial per-species structure).

Each of the 4 species (indices matching
`OnnxSpeciesPredictor.DEFAULT_LABELS`) is generated from:
  - a species-specific nucleotide composition bias (a probability
    distribution over A/C/G/T used to draw the bulk of each sequence), and
  - one or two species-specific short motifs stochastically injected at
    random positions, so the signal is present but noisy rather than a
    deterministic giveaway.

Generation is fully deterministic given a seed (via
`numpy.random.default_rng`), so training runs are reproducible.
"""

from __future__ import annotations

import numpy as np

BASES = ("A", "C", "G", "T")

# Species order matches OnnxSpeciesPredictor.DEFAULT_LABELS exactly:
#   0 -> Quercus robur, 1 -> Pinus sylvestris,
#   2 -> Fagus sylvatica, 3 -> Betula pendula
SPECIES_NAMES = [
    "Quercus robur",
    "Pinus sylvestris",
    "Fagus sylvatica",
    "Betula pendula",
]

# Per-species (A, C, G, T) draw probabilities — deliberately close to
# uniform (0.25 each) with only a small per-species tilt, so the resulting
# k-mer frequency signal is learnable but far from cleanly separable
# (large tilts made the synthetic classes trivially separable, pushing
# accuracy to ~100% — not representative of real genomic data).
_DELTA = 0.035
SPECIES_COMPOSITIONS: list[tuple[float, float, float, float]] = [
    (0.25 + _DELTA, 0.25 - _DELTA, 0.25 - _DELTA, 0.25 + _DELTA),  # Quercus robur
    (0.25 - _DELTA, 0.25 + _DELTA, 0.25 + _DELTA, 0.25 - _DELTA),  # Pinus sylvestris
    (0.25 + 0.7 * _DELTA, 0.25 + 0.3 * _DELTA, 0.25 - 0.7 * _DELTA, 0.25 - 0.3 * _DELTA),  # Fagus sylvatica
    (0.25 - 0.3 * _DELTA, 0.25 - 0.7 * _DELTA, 0.25 + 0.3 * _DELTA, 0.25 + 0.7 * _DELTA),  # Betula pendula
]

# Per-species short motifs, stochastically injected (not guaranteed) at
# random positions. Kept short (5-6 nt) so they perturb but don't dominate
# the 64-dim k-mer frequency signal.
SPECIES_MOTIFS: list[list[str]] = [
    ["ACGGT", "TTAGCA"],
    ["TGCAAC", "GGTCA"],
    ["CCGTAA", "AGTCG"],
    ["GTACCA", "CATGGA"],
]


def generate_dataset(
    n_per_class: int = 750,
    min_len: int = 200,
    max_len: int = 600,
    motif_inject_prob: float = 0.3,
    seed: int = 42,
) -> tuple[list[str], list[int]]:
    """Generates a synthetic labeled dataset of DNA sequences.

    Args:
        n_per_class: number of sequences to generate per species (4 species
            total, so total dataset size is 4 * n_per_class).
        min_len: minimum sequence length (inclusive).
        max_len: maximum sequence length (inclusive).
        motif_inject_prob: probability that a given sequence receives one or
            more species-specific motif injections.
        seed: RNG seed for full reproducibility.

    Returns:
        (sequences, labels) — parallel lists; labels are ints 0..3 matching
        SPECIES_NAMES / DEFAULT_LABELS order.
    """
    rng = np.random.default_rng(seed)
    sequences: list[str] = []
    labels: list[int] = []

    for species_idx, composition in enumerate(SPECIES_COMPOSITIONS):
        motifs = SPECIES_MOTIFS[species_idx]
        for _ in range(n_per_class):
            length = int(rng.integers(min_len, max_len + 1))
            drawn = rng.choice(BASES, size=length, p=composition)
            seq_chars = list(drawn)

            if rng.random() < motif_inject_prob:
                n_motifs = int(rng.integers(1, 3))  # 1 or 2 injections
                for _ in range(n_motifs):
                    motif = motifs[int(rng.integers(0, len(motifs)))]
                    if len(seq_chars) > len(motif):
                        pos = int(rng.integers(0, len(seq_chars) - len(motif) + 1))
                        seq_chars[pos : pos + len(motif)] = list(motif)

            sequences.append("".join(seq_chars))
            labels.append(species_idx)

    return sequences, labels
