"""Unit tests for forgenius_source.py — the FORGENIUS nuclear-SNP loader.

All tests run offline against small canned fixtures (a hand-written VCF and
an in-memory openpyxl workbook) — never a live Figshare/PMC call.
"""

from __future__ import annotations

import gzip
import math

import numpy as np
import openpyxl
import pytest

import forgenius_source as fs

# Canned VCF: 3 samples (2 GCUs: GBR00001 has 2 individuals, POL99999 has 1).
# Sites exercise: normal biallelic (bare GT), a missing call (reduces AN), a
# multiallelic site (must be skipped regardless of MAF), an invariant site
# (MAF=0, filtered out by any positive min_maf), and — mirroring the real
# GATK-derived FORGENIUS species (Fagus/Quercus/Betula, as opposed to the
# array-derived Pinus) — composite FORMAT columns where GT is NOT the bare
# token and its position varies line to line.
_VCF_LINES = [
    "##fileformat=VCFv4.2",
    '##INFO=<ID=AC,Number=A,Type=Integer,Description="Allele count in genotypes">',
    '##INFO=<ID=AN,Number=1,Type=Integer,Description="Total number of alleles in called genotypes">',
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tGBR00001_1\tGBR00001_2\tPOL99999-3",
    "0\t0\tSITE1\tA\tG\t.\t.\tAC=1;AN=6\tGT\t0/1\t0/0\t0/0",  # maf=1/6≈0.167, bare GT
    "0\t0\tSITE2\tA\tG\t.\t.\tAC=3;AN=6\tGT\t0/1\t1/1\t0/0",  # maf=3/6=0.5, bare GT
    "0\t0\tSITE3\tA\tG\t.\t.\tAC=1;AN=4\tGT\t./.\t0/1\t0/1",  # maf=1/4=0.25, one missing
    "0\t0\tSITE4\tA\tT,G\t.\t.\tAC=1,2;AN=6\tGT\t0/1\t1/2\t0/0",  # multiallelic, must be skipped
    "0\t0\tSITE5\tA\tG\t.\t.\tAC=0;AN=6\tGT\t0/0\t0/0\t0/0",  # maf=0, filtered by min_maf>0
    # GT first in a composite FORMAT (typical real GATK layout).
    "0\t0\tSITE6\tA\tG\t.\t.\tAC=3;AN=6\tGT:AD:DP:GQ\t0/1:10,7:17:99\t1/1:0,24:24:72\t0/0:24,0:24:72",  # maf=0.5
    # GT NOT first — proves the index is looked up per line, not hardcoded.
    "0\t0\tSITE7\tA\tG\t.\t.\tAC=1;AN=6\tAD:GT:DP\t10,7:0/1:17\t24,0:0/0:24\t24,0:0/0:24",  # maf=1/6
]


@pytest.fixture
def canned_vcf(tmp_path):
    path = tmp_path / "Test_species_SNP_sampleFilt_V1.vcf.gz"
    with gzip.open(path, "wt") as f:
        f.write("\n".join(_VCF_LINES) + "\n")
    return path


@pytest.fixture
def canned_table_s1(tmp_path):
    path = tmp_path / "table_s1.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Table S1"
    ws.append(["EUFGIS Code", "Country", "Environmental Zone", "Latitude", "Longitude", "Altitude"])
    ws.append(["GBR00001", "GBR", "Atlantic", 51.5, -1.5, 100])
    ws.append(["POL99999", "POL", "Continental", 52.7, 23.9, 150])
    wb.save(path)
    return path


# --- pure functions -------------------------------------------------------

def test_genotype_to_dosage():
    assert fs._genotype_to_dosage("0/0") == 0.0
    assert fs._genotype_to_dosage("0/1") == 1.0
    assert fs._genotype_to_dosage("1/0") == 1.0
    assert fs._genotype_to_dosage("1/1") == 2.0
    assert fs._genotype_to_dosage("1|0") == 1.0
    assert math.isnan(fs._genotype_to_dosage("./."))


def test_site_maf_biallelic():
    assert fs._site_maf("AC=1;AN=6", "G") == pytest.approx(1 / 6)
    assert fs._site_maf("AC=5;AN=6", "G") == pytest.approx(1 / 6)  # symmetric (minor allele)
    assert fs._site_maf("AC=3;AN=6", "G") == pytest.approx(0.5)


def test_site_maf_multiallelic_returns_none():
    assert fs._site_maf("AC=1,2;AN=6", "T,G") is None


def test_site_maf_missing_info_returns_none():
    assert fs._site_maf("PR", "G") is None


def test_extract_gcu_code_handles_both_separators():
    assert fs.extract_gcu_code("GBR00001_282") == "GBR00001"
    assert fs.extract_gcu_code("AUT00032-001") == "AUT00032"
    assert fs.extract_gcu_code("not-a-code") is None


def test_mean_impute_fills_nan_with_column_mean():
    matrix = np.array([[0.0, np.nan], [2.0, 4.0], [np.nan, 6.0]], dtype=np.float32)
    imputed = fs._mean_impute(matrix)
    assert not np.isnan(imputed).any()
    assert imputed[0, 1] == pytest.approx(5.0)  # mean of [4.0, 6.0]
    assert imputed[2, 0] == pytest.approx(1.0)  # mean of [0.0, 2.0]


# --- VCF selection/decoding ------------------------------------------------

def test_select_top_snps_filters_multiallelic_and_invariant(canned_vcf):
    sample_ids, gt_tails, gt_indices, mafs = fs._select_top_snps(canned_vcf, max_snps=10, min_maf=0.1)
    assert sample_ids == ["GBR00001_1", "GBR00001_2", "POL99999-3"]
    # SITE4 (multiallelic) and SITE5 (maf=0) must be excluded;
    # SITE1/2/3/6/7 kept (bare-GT and composite-FORMAT sites alike).
    assert len(gt_tails) == 5
    expected = [1 / 6, 0.5, 0.25, 0.5, 1 / 6]
    assert sorted(round(m, 3) for m in mafs) == sorted(round(m, 3) for m in expected)


def test_select_top_snps_finds_gt_index_per_line(canned_vcf):
    """SITE6's FORMAT is `GT:AD:DP:GQ` (GT at index 0); SITE7's is
    `AD:GT:DP` (GT at index 1) — proves the index is read per line, not
    hardcoded, which is exactly the bug real GATK-derived FORGENIUS VCFs
    (Fagus/Quercus/Betula) hit when this assumed a bare GT token.
    """
    _, gt_tails, gt_indices, mafs = fs._select_top_snps(canned_vcf, max_snps=10, min_maf=0.1)
    by_maf = dict(zip((round(m, 3) for m in mafs), gt_indices))
    # SITE6 (maf=0.5, composite "GT:AD:DP:GQ") must resolve GT at index 0.
    # SITE2 also has maf=0.5 but bare GT (index 0 too) — both are 0 here,
    # so this mainly guards against a regression to a fixed wrong index.
    assert 0 in gt_indices
    assert 1 in gt_indices  # SITE7's "AD:GT:DP" — GT is NOT first


def test_select_top_snps_respects_max_snps_cap(canned_vcf):
    _, gt_tails, _gt_indices, mafs = fs._select_top_snps(canned_vcf, max_snps=2, min_maf=0.1)
    assert len(gt_tails) == 2
    # Must keep the two highest-MAF sites (both 0.5: SITE2 and SITE6).
    assert min(mafs) == pytest.approx(0.5)
    assert max(mafs) == pytest.approx(0.5)


def test_decode_genotype_matrix_maps_missing_to_nan(canned_vcf):
    sample_ids, gt_tails, gt_indices, _ = fs._select_top_snps(canned_vcf, max_snps=10, min_maf=0.1)
    matrix = fs._decode_genotype_matrix(gt_tails, gt_indices, n_samples=len(sample_ids))
    assert matrix.shape == (3, 5)
    assert np.isnan(matrix).sum() == 1  # SITE3's "./." for GBR00001_1


def test_decode_genotype_matrix_handles_composite_format(canned_vcf):
    """Regression test for the real bug: decoding SITE7 (FORMAT="AD:GT:DP",
    GT at index 1) must extract "0/1"/"0/0" from the GT slot, not the whole
    composite token, and not the AD slot.
    """
    sample_ids, gt_tails, gt_indices, mafs = fs._select_top_snps(canned_vcf, max_snps=10, min_maf=0.1)
    matrix = fs._decode_genotype_matrix(gt_tails, gt_indices, n_samples=len(sample_ids))
    site7_col = [i for i, m in enumerate(mafs) if round(m, 3) == round(1 / 6, 3) and gt_indices[i] == 1]
    assert site7_col, "SITE7 (GT at index 1) should have survived the MAF filter"
    col = matrix[:, site7_col[0]]
    # GBR00001_1="0/1"->1, GBR00001_2="0/0"->0, POL99999-3="0/0"->0
    np.testing.assert_array_equal(col, np.array([1.0, 0.0, 0.0], dtype=np.float32))


# --- Table S1 parsing -------------------------------------------------------

def test_load_gcu_coordinates(canned_table_s1):
    coords = fs.load_gcu_coordinates(canned_table_s1)
    assert coords["GBR00001"] == {"lat": 51.5, "lon": -1.5, "country": "GBR"}
    assert coords["POL99999"]["lat"] == pytest.approx(52.7)
    assert coords["POL99999"]["lon"] == pytest.approx(23.9)


def test_load_gcu_coordinates_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        fs.load_gcu_coordinates(tmp_path / "does_not_exist.xlsx")


# --- end-to-end fetch_genotype_dataset (network mocked via monkeypatch) ----

def test_fetch_genotype_dataset_joins_and_imputes(canned_vcf, canned_table_s1, monkeypatch):
    monkeypatch.setattr(fs, "_download_vcf", lambda species, cache_dir, refresh_cache: canned_vcf)

    X, coordinates, sample_ids = fs.fetch_genotype_dataset(
        "Test species", table_s1_path=canned_table_s1, max_snps=10, min_maf=0.1, min_samples=1
    )
    assert X.shape == (3, 5)
    assert not np.isnan(X).any()
    assert len(coordinates) == 3
    assert sample_ids == ["GBR00001_1", "GBR00001_2", "POL99999-3"]
    assert coordinates[2] == pytest.approx((52.7, 23.9))


def test_fetch_genotype_dataset_drops_unmatched_gcus(canned_vcf, tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "_download_vcf", lambda species, cache_dir, refresh_cache: canned_vcf)

    # Table S1 with only GBR00001 — POL99999-3 has no matching coordinate row.
    path = tmp_path / "partial_table_s1.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["EUFGIS Code", "Country", "Latitude", "Longitude"])
    ws.append(["GBR00001", "GBR", 51.5, -1.5])
    wb.save(path)

    X, coordinates, sample_ids = fs.fetch_genotype_dataset(
        "Test species", table_s1_path=path, max_snps=10, min_maf=0.1, min_samples=1
    )
    assert X.shape[0] == 2
    assert all(s.startswith("GBR00001") for s in sample_ids)


def test_fetch_genotype_dataset_raises_below_min_samples(canned_vcf, canned_table_s1, monkeypatch):
    monkeypatch.setattr(fs, "_download_vcf", lambda species, cache_dir, refresh_cache: canned_vcf)

    with pytest.raises(RuntimeError, match="below the minimum"):
        fs.fetch_genotype_dataset(
            "Test species", table_s1_path=canned_table_s1, max_snps=10, min_maf=0.1, min_samples=100
        )
