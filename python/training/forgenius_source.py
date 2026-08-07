"""Real nuclear-SNP genotype loader over the FORGENIUS project's public data
(EU H2020, successor to GenTree; Pinosio et al., Molecular Ecology Resources
2026), for Python-only validation of whether genotype-based features predict
geographic provenance better than the current k-mer-composition approach.

This is deliberately NOT wired into `train_spatial.py`/`flow_spatial.py` —
see `forgenius_validate.py`'s module docstring for why (per-species feature
space, no ONNX export, no production manifest).

Data: filtered, GATK/array-called SNP VCFs for 23 forest tree species,
freely downloadable (CC BY 4.0, no login) from Figshare, DOI
10.6084/m9.figshare.28741400. Verified directly (not just from the paper)
while building this:

- FORMAT is always simply `GT` (`0/0`/`0/1`/`1/0`/`1/1`, `./.` for missing).
- INFO carries `AC`/`AN` (allele count / total alleles), enough to compute
  minor allele frequency without touching genotypes.
- `CHROM`/`POS` are placeholder `0`/`0` (`##INFO=<ID=PR,...,"Provisional
  reference allele, may not be based on real reference genome">`) — these
  SNPs are not anchored to genome coordinates. Irrelevant for this
  validation script; would matter for a future genome-alignment pipeline.
- Sample IDs are `<EUFGIS GCU code><individual id>`, e.g. "GBR00001_282" —
  the GCU code is embedded directly, so per-sample geography only needs a
  GCU-code -> (country, lat, lon) lookup.
- Country-code coverage per species (checked directly against VCF sample
  names, all 4 target species): NO Polish samples in any of them. This data
  does not close the Polish-provenance gap — see README.

The GCU -> coordinate table (the paper's Table S1 supplementary file) sits
behind a bot-defense proof-of-work challenge on PMC's file server. It's a
genuine Open Access file, gated only against scripted access — download it
manually via browser and pass its path to `load_gcu_coordinates`.
"""

from __future__ import annotations

import gzip
import heapq
import re
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl

from synth_data import SPECIES_NAMES

FIGSHARE_ARTICLE_ID = 28741400
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "data" / "forgenius_cache"
DEFAULT_TABLE_S1_PATH = DEFAULT_CACHE_DIR / "table_s1_gcu.xlsx"
MIN_SAMPLES = 20

_INFO_AC_RE = re.compile(r"(?:^|;)AC=(\d+)(?:;|$)")
_INFO_AN_RE = re.compile(r"(?:^|;)AN=(\d+)(?:;|$)")
_GCU_CODE_RE = re.compile(r"^([A-Za-z]{3}\d+)")


def _vcf_filename(species: str) -> str:
    return f"{species.replace(' ', '_')}_SNP_sampleFilt_V1.vcf.gz"


def _resolve_download_url(species: str) -> str:
    """Looks up the current Figshare download_url for a species' VCF by
    filename match against the live API, rather than hardcoding a numeric
    file ID — those churn across dataset versions (confirmed: they differed
    between two API calls made minutes apart while building this).
    """
    url = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
    with urllib.request.urlopen(url) as resp:
        import json

        article = json.load(resp)
    filename = _vcf_filename(species)
    for f in article["files"]:
        if f["name"] == filename:
            return f["download_url"]
    raise RuntimeError(f"No FORGENIUS VCF file named {filename!r} found in Figshare article {FIGSHARE_ARTICLE_ID}.")


def _download_vcf(species: str, cache_dir: Path, refresh_cache: bool) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / _vcf_filename(species)
    if path.exists() and not refresh_cache:
        return path

    download_url = _resolve_download_url(species)
    with urllib.request.urlopen(download_url) as resp, open(path, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    return path


def _gt_field_index(format_field: str) -> int:
    """Finds GT's position within a line's FORMAT column.

    FORGENIUS VCFs are NOT uniform here: the array-derived species (e.g.
    Pinus sylvestris) use a bare `GT` FORMAT, while the GATK/SPET-derived
    species (e.g. Fagus sylvatica, Quercus robur, Betula pendula) use a
    composite FORMAT like `GT:AD:DP:GQ:PGT:PID:PL:PS` that also varies
    line-to-line within the same file (some sites carry PGT/PID phasing
    fields, some don't) — so GT's index must be looked up per line, not
    assumed to be a fixed position (even though it happens to always be
    first in practice).
    """
    parts = format_field.split(":")
    try:
        return parts.index("GT")
    except ValueError:
        raise ValueError(f"FORMAT field {format_field!r} does not contain a GT subfield.")


def _genotype_to_dosage(token: str, gt_index: int = 0) -> float:
    """Maps a VCF sample token to an additive dosage: 0/0->0, het->1,
    1/1->2, missing->NaN. Handles both unphased ("/") and phased ("|")
    separators, and both a bare GT token ("0/1") and a composite
    FORMAT-defined token ("0/1:24,0:24:72:.:.:0,72,839:.", via `gt_index`).
    """
    parts = token.split(":")
    gt = parts[gt_index] if gt_index < len(parts) else "."
    alleles = gt.replace("|", "/").split("/")
    if len(alleles) != 2 or "." in alleles:
        return float("nan")
    return float(int(alleles[0]) + int(alleles[1]))


def _site_maf(info: str, alt: str) -> float | None:
    """Returns the minor allele frequency for a biallelic site from its INFO
    field's AC/AN values, or None if the site is multiallelic or AC/AN are
    missing/unparsable.
    """
    if "," in alt:
        return None  # multiallelic — out of scope for this validation script
    ac_match = _INFO_AC_RE.search(info)
    an_match = _INFO_AN_RE.search(info)
    if not ac_match or not an_match:
        return None
    an = int(an_match.group(1))
    if an == 0:
        return None
    af = int(ac_match.group(1)) / an
    return min(af, 1.0 - af)


def _select_top_snps(vcf_path: Path, max_snps: int, min_maf: float) -> tuple[list[str], list[str], list[int], list[float]]:
    """Single streaming pass over the (possibly huge) VCF: cheaply computes
    MAF per site from INFO without touching genotype columns, and keeps only
    the top `max_snps` sites by MAF via a bounded min-heap — so memory stays
    O(max_snps * n_samples) regardless of total file size (some FORGENIUS
    VCFs run into the hundreds of MB / millions of sites).

    Returns (sample_ids, kept_genotype_tail_strings, kept_gt_indices,
    kept_mafs) — the tail strings are the raw tab-joined genotype columns
    (fields[9:]) for the surviving sites only, and `kept_gt_indices` is each
    site's GT position within its own FORMAT column (this varies line to
    line — see `_gt_field_index`'s docstring). Per-sample GT decoding
    happens later, bounded to `max_snps` sites instead of the full file.
    Sites whose FORMAT column has no GT subfield are skipped.
    """
    heap: list[tuple[float, int, int, str]] = []  # (maf, tiebreak_counter, gt_index, gt_tail)
    counter = 0
    sample_ids: list[str] = []

    with gzip.open(vcf_path, "rt") as fh:
        for line in fh:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                sample_ids = line.rstrip("\n").split("\t")[9:]
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 10:
                continue
            alt, info = fields[4], fields[7]
            maf = _site_maf(info, alt)
            if maf is None or maf < min_maf:
                continue
            try:
                gt_index = _gt_field_index(fields[8])
            except ValueError:
                continue

            gt_tail = "\t".join(fields[9:])
            counter += 1
            entry = (maf, counter, gt_index, gt_tail)
            if len(heap) < max_snps:
                heapq.heappush(heap, entry)
            elif maf > heap[0][0]:
                heapq.heapreplace(heap, entry)

    if not sample_ids:
        raise RuntimeError(f"No #CHROM header line found in {vcf_path} — not a valid VCF.")

    heap.sort(key=lambda t: t[0], reverse=True)
    mafs = [h[0] for h in heap]
    gt_indices = [h[2] for h in heap]
    gt_tails = [h[3] for h in heap]
    return sample_ids, gt_tails, gt_indices, mafs


def _decode_genotype_matrix(gt_tails: list[str], gt_indices: list[int], n_samples: int) -> np.ndarray:
    """Decodes the surviving sites' raw genotype-column strings into a dense
    (n_samples, n_sites) dosage matrix (float32, NaN for missing calls).
    """
    n_sites = len(gt_tails)
    matrix = np.full((n_samples, n_sites), np.nan, dtype=np.float32)
    for site_idx, (tail, gt_index) in enumerate(zip(gt_tails, gt_indices)):
        tokens = tail.split("\t")
        for sample_idx, token in enumerate(tokens):
            matrix[sample_idx, site_idx] = _genotype_to_dosage(token, gt_index)
    return matrix


def _mean_impute(matrix: np.ndarray) -> np.ndarray:
    """Mean-imputes NaN entries per column (site), in place semantics
    returned as a new array. A column that's entirely NaN is imputed to 0.
    """
    out = matrix.copy()
    col_means = np.nanmean(out, axis=0)
    col_means = np.nan_to_num(col_means, nan=0.0)
    nan_mask = np.isnan(out)
    out[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    return out


def extract_gcu_code(sample_id: str) -> str | None:
    """Extracts the EUFGIS GCU code prefix from a FORGENIUS sample ID, e.g.
    "GBR00001_282" -> "GBR00001", "AUT00032-001" -> "AUT00032" (handles both
    observed separator styles).
    """
    m = _GCU_CODE_RE.match(sample_id)
    return m.group(1) if m else None


def load_gcu_coordinates(table_s1_path: Path | str = DEFAULT_TABLE_S1_PATH) -> dict[str, dict[str, Any]]:
    """Parses the manually-downloaded Table S1 supplementary file (GCU
    EUFGIS code, country, geographic location, altitude, sample counts per
    species) into {gcu_code: {"lat": float, "lon": float, "country": str}}.

    Column matching is done by header-keyword search rather than hardcoded
    column indices, since the exact header wording wasn't directly observed
    while building this (the file is gated behind a bot-defense challenge —
    see module docstring) and may need a small adjustment once opened.
    """
    table_s1_path = Path(table_s1_path)
    if not table_s1_path.exists():
        raise FileNotFoundError(
            f"Table S1 not found at {table_s1_path}. Download it manually (browser) from the "
            "paper's Supporting Information (MEN-26-e70115-s008.xlsx) and save it there — "
            "see forgenius_source.py's module docstring."
        )

    wb = openpyxl.load_workbook(table_s1_path, read_only=True, data_only=True)

    header_row_idx = None
    header = None
    ws = None
    for candidate_ws in wb.worksheets:
        for row_idx, row in enumerate(candidate_ws.iter_rows(min_row=1, max_row=10, values_only=True), start=1):
            lowered = [str(c).strip().lower() if c is not None else "" for c in row]
            if any("eufgis" in c or "gcu" in c for c in lowered) and any("lat" in c for c in lowered):
                ws, header_row_idx, header = candidate_ws, row_idx, lowered
                break
        if header is not None:
            break

    if header is None:
        raise RuntimeError(
            f"Could not find a header row containing GCU-code and latitude columns in {table_s1_path}. "
            "Check the file's actual column names and adjust load_gcu_coordinates()'s keyword matching."
        )

    def _find_col(*keywords: str) -> int:
        for idx, name in enumerate(header):
            if any(kw in name for kw in keywords):
                return idx
        raise RuntimeError(f"Could not find a column matching {keywords!r} in header {header!r}.")

    code_col = _find_col("eufgis", "gcu")
    lat_col = _find_col("lat")
    lon_col = _find_col("lon")
    try:
        country_col = _find_col("country")
    except RuntimeError:
        country_col = None

    result: dict[str, dict[str, Any]] = {}
    for row in ws.iter_rows(min_row=header_row_idx + 1, values_only=True):
        if row[code_col] is None:
            continue
        code = str(row[code_col]).strip().upper()
        try:
            lat, lon = float(row[lat_col]), float(row[lon_col])
        except (TypeError, ValueError):
            continue
        result[code] = {
            "lat": lat,
            "lon": lon,
            "country": str(row[country_col]).strip() if country_col is not None and row[country_col] else None,
        }
    return result


def fetch_genotype_dataset(
    species: str,
    table_s1_path: Path | str = DEFAULT_TABLE_S1_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    max_snps: int = 2000,
    min_maf: float = 0.1,
    refresh_cache: bool = False,
    min_samples: int = MIN_SAMPLES,
) -> tuple[np.ndarray, list[tuple[float, float]], list[str]]:
    """Builds a (genotype_matrix, coordinates, sample_ids) dataset for one
    species: downloads/caches its FORGENIUS VCF, keeps the top `max_snps`
    biallelic sites by minor allele frequency (>= `min_maf`), mean-imputes
    missing calls, and joins each sample's embedded GCU code to real
    (lat, lon) coordinates via `load_gcu_coordinates`.

    Samples whose GCU code isn't found in Table S1 are dropped. Raises
    RuntimeError if fewer than `min_samples` remain — refuses to silently
    validate on too little real data, mirroring `ncbi_source.py`'s
    convention.
    """
    cache_dir = Path(cache_dir)
    vcf_path = _download_vcf(species, cache_dir, refresh_cache)
    sample_ids, gt_tails, gt_indices, _mafs = _select_top_snps(vcf_path, max_snps=max_snps, min_maf=min_maf)

    genotype_matrix = _decode_genotype_matrix(gt_tails, gt_indices, n_samples=len(sample_ids))
    genotype_matrix = _mean_impute(genotype_matrix)

    gcu_coords = load_gcu_coordinates(table_s1_path)

    kept_rows: list[int] = []
    coordinates: list[tuple[float, float]] = []
    kept_sample_ids: list[str] = []
    for idx, sample_id in enumerate(sample_ids):
        code = extract_gcu_code(sample_id)
        entry = gcu_coords.get(code) if code else None
        if entry is None:
            continue
        kept_rows.append(idx)
        coordinates.append((entry["lat"], entry["lon"]))
        kept_sample_ids.append(sample_id)

    X = genotype_matrix[kept_rows, :]

    if X.shape[0] < min_samples:
        raise RuntimeError(
            f"Only {X.shape[0]} {species} samples had a GCU code matching Table S1 "
            f"(out of {len(sample_ids)} in the VCF) — below the minimum of {min_samples}. "
            "Check that Table S1 was downloaded correctly and covers this species."
        )
    return X, coordinates, kept_sample_ids
