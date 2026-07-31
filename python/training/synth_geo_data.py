"""Synthetic labeled dataset generator for Path B (Geographic Provenance /
Origin) standing in for real curated FASTA/FASTQ genomic data tied to a
known collection site (per the project brief: models are developed offline
against representative data; here we don't yet have a curated real
reference dataset tying individual nuclear SNP profiles to GPS coordinates,
so we synthesize one with learnable-but-noisy per-region structure — the
same approach `synth_data.py` takes for Path A).

Each of several provenance micro-regions is generated from:
  - a region-specific nucleotide composition bias (a probability
    distribution over A/C/G/T used to draw the bulk of each sequence), and
  - one or two region-specific short motifs stochastically injected at
    random positions,
mirroring `synth_data.py`. The regression target, unlike Path A's discrete
species label, is a continuous (latitude, longitude) pair: each sequence's
target is its region's center coordinate plus Gaussian jitter, so the task
is a genuine regression problem (individuals within a region still vary)
rather than a degenerate point-mass-per-class target.

Generation is fully deterministic given a seed (via
`numpy.random.default_rng`), so training runs are reproducible.
"""

from __future__ import annotations

import numpy as np

BASES = ("A", "C", "G", "T")

# Provenance micro-regions: named, real-ish European tree-collection sites
# spread widely enough apart (several degrees lat/lon) that per-region
# jitter (see `generate_geo_dataset`) doesn't blur one region into another.
REGION_NAMES = [
    "New Forest, UK",
    "Fontainebleau, FR",
    "Black Forest, DE",
    "Bialowieza, PL",
    "Southern Norway",
]

# (latitude, longitude) in decimal degrees (WGS84), matching REGION_NAMES order.
REGION_CENTERS: list[tuple[float, float]] = [
    (50.8, -1.6),
    (48.4, 2.7),
    (48.1, 8.2),
    (52.7, 23.9),
    (59.9, 8.5),
]

# Per-region (A, C, G, T) draw probabilities — a moderate per-region tilt
# around uniform (0.25 each). Regressing a *continuous* (lat, lon) target
# from a composition signal needs a stronger tilt than Path A's discrete
# 4-way classification did (SPECIES_COMPOSITIONS uses 0.035): with only
# five widely-spaced regions and no adjacency structure to exploit, a
# weaker tilt leaves the model barely beating a mean-coordinate baseline.
# 0.08 keeps regions learnable-but-noisy (a fitted model clearly beats the
# baseline, with no train/test generalization gap) rather than either
# indistinguishable or trivially separable.
_DELTA = 0.08
REGION_COMPOSITIONS: list[tuple[float, float, float, float]] = [
    (0.25 + _DELTA, 0.25 - _DELTA, 0.25 - _DELTA, 0.25 + _DELTA),  # New Forest, UK
    (0.25 - _DELTA, 0.25 + _DELTA, 0.25 + _DELTA, 0.25 - _DELTA),  # Fontainebleau, FR
    (0.25 + 0.7 * _DELTA, 0.25 + 0.3 * _DELTA, 0.25 - 0.7 * _DELTA, 0.25 - 0.3 * _DELTA),  # Black Forest, DE
    (0.25 - 0.3 * _DELTA, 0.25 - 0.7 * _DELTA, 0.25 + 0.3 * _DELTA, 0.25 + 0.7 * _DELTA),  # Bialowieza, PL
    (0.25 + 0.5 * _DELTA, 0.25 - 0.5 * _DELTA, 0.25 + 0.5 * _DELTA, 0.25 - 0.5 * _DELTA),  # Southern Norway
]

# Per-region short motifs, stochastically injected (not guaranteed) at
# random positions. Kept short (5-6 nt) so they perturb but don't dominate
# the 64-dim k-mer frequency signal. Distinct from SPECIES_MOTIFS since this
# is a separate synthetic signal (nuclear SNPs) from Path A's (chloroplast
# markers), even though both currently share the same placeholder k-mer
# featurization.
REGION_MOTIFS: list[list[str]] = [
    ["AACCGT", "TGGAC"],
    ["CCTAGA", "GATCC"],
    ["GGAATC", "TCCGA"],
    ["TTCGGA", "ACCTG"],
    ["CAGGTT", "GTAAC"],
]

# Gaussian jitter (degrees) applied around each region's center so
# individuals within a region still vary — this is what makes the target a
# genuine regression problem rather than a per-class point mass. Chosen
# small relative to inter-region spacing (several degrees) so regions stay
# well-separated.
DEFAULT_JITTER_SIGMA_LAT = 0.15
DEFAULT_JITTER_SIGMA_LON = 0.2


def generate_geo_dataset(
    n_per_region: int = 750,
    min_len: int = 200,
    max_len: int = 600,
    motif_inject_prob: float = 0.3,
    seed: int = 42,
    jitter_sigma_lat: float = DEFAULT_JITTER_SIGMA_LAT,
    jitter_sigma_lon: float = DEFAULT_JITTER_SIGMA_LON,
) -> tuple[list[str], list[tuple[float, float]]]:
    """Generates a synthetic labeled dataset of DNA sequences for provenance
    regression.

    Args:
        n_per_region: number of sequences to generate per provenance region
            (5 regions total, so total dataset size is 5 * n_per_region).
        min_len: minimum sequence length (inclusive).
        max_len: maximum sequence length (inclusive).
        motif_inject_prob: probability that a given sequence receives one or
            more region-specific motif injections.
        seed: RNG seed for full reproducibility.
        jitter_sigma_lat: standard deviation (degrees) of Gaussian jitter
            added to the region center's latitude for each sequence.
        jitter_sigma_lon: standard deviation (degrees) of Gaussian jitter
            added to the region center's longitude for each sequence.

    Returns:
        (sequences, coordinates) — parallel lists; coordinates are
        (latitude, longitude) tuples in decimal degrees.
    """
    rng = np.random.default_rng(seed)
    sequences: list[str] = []
    coordinates: list[tuple[float, float]] = []

    for region_idx, composition in enumerate(REGION_COMPOSITIONS):
        motifs = REGION_MOTIFS[region_idx]
        center_lat, center_lon = REGION_CENTERS[region_idx]
        for _ in range(n_per_region):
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
            lat = center_lat + rng.normal(0.0, jitter_sigma_lat)
            lon = center_lon + rng.normal(0.0, jitter_sigma_lon)
            coordinates.append((float(lat), float(lon)))

    return sequences, coordinates
