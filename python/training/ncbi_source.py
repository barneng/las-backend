"""Real-data loader over NCBI Entrez (GenBank), as a drop-in alternative to
`synth_data.generate_dataset` / `synth_geo_data.generate_geo_dataset`.

Returns the same (sequences, labels) / (sequences, coordinates) shapes as
their synthetic counterparts, so `train.py` / `train_spatial.py` don't need
to change their downstream QC/featurize/train/export/validate code at all —
only the `generate_data()` step dispatches here when `source="ncbi"`.

Species queried are `synth_data.SPECIES_NAMES` (the single source of truth
for label order, shared with the synthetic generator) against three marker
genes named in the project brief: rbcL, matK (chloroplast), and ITS
(nuclear). Per-species/gene raw GenBank records are cached to disk so
repeat runs don't re-hit NCBI (and so tests can run against small canned
fixtures instead of the network).

Geographic note: only a minority of GenBank nucleotide records carry a
`/lat_lon` qualifier on their `source` feature, so `fetch_geo_dataset`'s
yield is small relative to the full record count. Coverage is *not*
US-only — a live spot check while building this module found records with
collection coordinates across the UK, continental Europe, and several
points inside Poland (including some in the Białowieża Forest area) — but
it is sparse and geographically uneven, not a curated regional survey. It's
a genuine improvement over synthetic data, not a full substitute for the
dedicated Polish/European provenance data the project is separately
pursuing.
"""

from __future__ import annotations

import io
import os
import re
import time
from pathlib import Path
from typing import Iterator

from Bio import Entrez, SeqIO
from Bio.Seq import UndefinedSequenceError

from synth_data import SPECIES_NAMES

# Query fragment per marker gene. rbcL/matK are reliably tagged via GenBank's
# [Gene] field; ITS records are inconsistently tagged that way (a live check
# found 0 hits via ITS[Gene] for species with 80-100+ actual ITS records), so
# ITS uses a free-text search on its full name instead.
MARKER_GENES: dict[str, str] = {
    "rbcL": "rbcL[Gene]",
    "matK": "matK[Gene]",
    "ITS": '"internal transcribed spacer"',
}

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data" / "ncbi_cache"
DEFAULT_MAX_PER_SPECIES = 300
MIN_SAMPLES = 20

# NCBI's documented rate limits: 3 req/s without an API key, 10 req/s with
# one. Applied as a fixed sleep after every esearch/efetch call.
_RATE_LIMIT_NO_KEY = 0.34
_RATE_LIMIT_WITH_KEY = 0.11

_LAT_LON_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([NS])\s+(-?\d+(?:\.\d+)?)\s*([EW])\s*$")


class NcbiConfigError(RuntimeError):
    """Raised when required NCBI configuration (contact email) is missing."""


def _configure_entrez() -> bool:
    """Sets Bio.Entrez.email/api_key from environment variables.

    Returns True if an API key was set (used to pick the faster rate limit).
    Raises NcbiConfigError if NCBI_EMAIL is unset — NCBI's usage policy
    requires a contact email on every Entrez request, and we will not
    hardcode a personal address into checked-in code.
    """
    email = os.environ.get("NCBI_EMAIL")
    if not email:
        raise NcbiConfigError(
            "NCBI_EMAIL environment variable is not set. NCBI's usage policy "
            "requires a contact email on every Entrez request — set NCBI_EMAIL "
            "to a real address before using --data-source ncbi."
        )
    Entrez.email = email
    api_key = os.environ.get("NCBI_API_KEY")
    if api_key:
        Entrez.api_key = api_key
    return bool(api_key)


def _rate_limit_sleep(has_api_key: bool) -> None:
    time.sleep(_RATE_LIMIT_WITH_KEY if has_api_key else _RATE_LIMIT_NO_KEY)


def _cache_path(cache_dir: Path, species: str, gene: str) -> Path:
    safe_species = species.replace(" ", "_")
    return cache_dir / f"{safe_species}_{gene}.gb"


def _esearch_ids(species: str, gene_query: str, retmax: int, has_api_key: bool) -> list[str]:
    term = f'"{species}"[Organism] AND {gene_query}'
    handle = Entrez.esearch(db="nucleotide", term=term, retmax=retmax)
    try:
        record = Entrez.read(handle)
    finally:
        handle.close()
    _rate_limit_sleep(has_api_key)
    return list(record["IdList"])


def _efetch_raw(ids: list[str], has_api_key: bool) -> str:
    handle = Entrez.efetch(db="nucleotide", id=",".join(ids), rettype="gb", retmode="text")
    try:
        text = handle.read()
    finally:
        handle.close()
    _rate_limit_sleep(has_api_key)
    return text


def _fetch_raw_records(
    species: str,
    gene: str,
    gene_query: str,
    max_records: int,
    cache_dir: Path,
    refresh_cache: bool,
    has_api_key: bool,
) -> str:
    """Returns raw GenBank text for one (species, gene) query, from the local
    cache if present (unless refresh_cache), otherwise fetched live and
    cached for next time.

    NOTE: the cache key is (species, gene) only — it does not encode
    `max_records`. Changing `max_per_species` on a subsequent call will keep
    reusing whatever was cached from the first fetch unless `refresh_cache`
    is passed.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, species, gene)
    if path.exists() and not refresh_cache:
        return path.read_text()

    ids = _esearch_ids(species, gene_query, retmax=max_records, has_api_key=has_api_key)
    text = _efetch_raw(ids, has_api_key=has_api_key) if ids else ""
    path.write_text(text)
    return text


def parse_lat_lon(value: str) -> tuple[float, float] | None:
    """Parses GenBank's `/lat_lon` qualifier format, e.g. "38.89 N 77.03 W",
    into signed (latitude, longitude) decimal degrees.

    Returns None if `value` doesn't match the expected format.
    """
    m = _LAT_LON_RE.match(value.strip())
    if not m:
        return None
    lat_val, lat_hem, lon_val, lon_hem = m.groups()
    lat = float(lat_val) * (1.0 if lat_hem == "N" else -1.0)
    lon = float(lon_val) * (1.0 if lon_hem == "E" else -1.0)
    return (lat, lon)


def _record_sequence(record) -> str | None:
    """Safely extracts a record's sequence as a string, or None if it isn't
    retrievable.

    Some GenBank records (e.g. ones assembled via a CONTIG join to other
    accessions) don't embed their own sequence data — Biopython represents
    that as an undefined Seq, and materializing it raises
    UndefinedSequenceError. Such records are skipped rather than crashing
    the whole fetch.
    """
    try:
        seq = str(record.seq)
    except UndefinedSequenceError:
        return None
    return seq or None


def _extract_lat_lon(record) -> tuple[float, float] | None:
    for feature in record.features:
        if feature.type != "source":
            continue
        raw = feature.qualifiers.get("lat_lon")
        if not raw:
            continue
        return parse_lat_lon(raw[0])
    return None


def _iter_records_for_species(
    species: str,
    genes: dict[str, str],
    max_per_species: int,
    cache_dir: Path,
    refresh_cache: bool,
    has_api_key: bool,
) -> Iterator:
    per_gene_cap = max(1, max_per_species // len(genes)) if genes else max_per_species
    for gene, gene_query in genes.items():
        raw = _fetch_raw_records(
            species, gene, gene_query, per_gene_cap, cache_dir, refresh_cache, has_api_key
        )
        if not raw:
            continue
        yield from SeqIO.parse(io.StringIO(raw), "genbank")


def fetch_species_dataset(
    species_names: list[str] = SPECIES_NAMES,
    genes: dict[str, str] = MARKER_GENES,
    max_per_species: int = DEFAULT_MAX_PER_SPECIES,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    refresh_cache: bool = False,
    min_samples: int = MIN_SAMPLES,
) -> tuple[list[str], list[int]]:
    """Path A: fetches real DNA sequences from NCBI for each species in
    `species_names`, labeled by index (matching SPECIES_NAMES order).

    Raises RuntimeError if the total usable sequence count falls below
    `min_samples` — refuses to train on too little real data rather than
    silently publishing a model fit on a handful of records.
    """
    cache_dir = Path(cache_dir)
    has_api_key = _configure_entrez()

    sequences: list[str] = []
    labels: list[int] = []
    for label_idx, species in enumerate(species_names):
        for rec in _iter_records_for_species(
            species, genes, max_per_species, cache_dir, refresh_cache, has_api_key
        ):
            seq = _record_sequence(rec)
            if not seq:
                continue
            sequences.append(seq)
            labels.append(label_idx)

    if len(sequences) < min_samples:
        raise RuntimeError(
            f"NCBI fetch returned only {len(sequences)} usable sequences across "
            f"{len(species_names)} species — below the minimum of {min_samples}. "
            "Check NCBI_EMAIL/network connectivity, or fall back to "
            "--data-source synthetic."
        )
    return sequences, labels


def fetch_geo_dataset(
    species_names: list[str] = SPECIES_NAMES,
    genes: dict[str, str] = MARKER_GENES,
    max_per_species: int = DEFAULT_MAX_PER_SPECIES,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    refresh_cache: bool = False,
    min_samples: int = MIN_SAMPLES,
) -> tuple[list[str], list[tuple[float, float]]]:
    """Path B: fetches real DNA sequences from NCBI that carry a parsable
    `/lat_lon` collection-site qualifier, paired with their real coordinates
    (no synthetic jitter needed).

    Raises RuntimeError if the total geo-tagged sequence count falls below
    `min_samples` — see `fetch_species_dataset`'s docstring; the same
    reasoning applies, and geo-tagged yield is typically much lower than the
    full per-species record count (see module docstring).
    """
    cache_dir = Path(cache_dir)
    has_api_key = _configure_entrez()

    sequences: list[str] = []
    coordinates: list[tuple[float, float]] = []
    for species in species_names:
        for rec in _iter_records_for_species(
            species, genes, max_per_species, cache_dir, refresh_cache, has_api_key
        ):
            seq = _record_sequence(rec)
            if not seq:
                continue
            coord = _extract_lat_lon(rec)
            if coord is None:
                continue
            sequences.append(seq)
            coordinates.append(coord)

    if len(sequences) < min_samples:
        raise RuntimeError(
            f"NCBI fetch returned only {len(sequences)} geo-tagged sequences "
            f"(with a parsable /lat_lon qualifier) across {len(species_names)} "
            f"species — below the minimum of {min_samples}. Only a minority of "
            "GenBank records carry collection-site coordinates; try raising "
            "max_per_species, or fall back to --data-source synthetic."
        )
    return sequences, coordinates
