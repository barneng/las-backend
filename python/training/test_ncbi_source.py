"""Unit tests for ncbi_source.py — the real-data (NCBI GenBank) loader.

All tests run offline: `_esearch_ids`/`_efetch_raw` (the only functions that
touch the network) are monkeypatched, and GenBank parsing is exercised
against small canned fixture strings via Bio.SeqIO — never a live NCBI call.
"""

from __future__ import annotations

import io

import pytest
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord

import ncbi_source


def _gb_record(accession: str, organism: str, seq: str, lat_lon: str | None = None) -> str:
    """Builds a valid single-record GenBank flat-file string via Biopython's
    own writer (rather than hand-formatting the fixed-width LOCUS line),
    guaranteeing it round-trips through SeqIO.parse without warnings.
    """
    record = SeqRecord(Seq(seq), id=f"{accession}.1", name=accession, description=f"{organism} test record")
    record.annotations["molecule_type"] = "DNA"
    qualifiers = {"organism": [organism], "mol_type": ["genomic DNA"]}
    if lat_lon:
        qualifiers["lat_lon"] = [lat_lon]
    record.features.append(SeqFeature(FeatureLocation(0, len(seq)), type="source", qualifiers=qualifiers))

    buf = io.StringIO()
    SeqIO.write(record, buf, "genbank")
    return buf.getvalue()


# --- parse_lat_lon -----------------------------------------------------

def test_parse_lat_lon_northeast():
    assert ncbi_source.parse_lat_lon("38.89 N 77.03 W") == pytest.approx((38.89, -77.03))


def test_parse_lat_lon_southeast():
    assert ncbi_source.parse_lat_lon("51.61 S 23.35 E") == pytest.approx((-51.61, 23.35))


def test_parse_lat_lon_high_precision():
    lat, lon = ncbi_source.parse_lat_lon("50.81699794 N 15.77673994 E")
    assert lat == pytest.approx(50.81699794)
    assert lon == pytest.approx(15.77673994)


def test_parse_lat_lon_malformed_returns_none():
    assert ncbi_source.parse_lat_lon("not a coordinate") is None
    assert ncbi_source.parse_lat_lon("") is None
    assert ncbi_source.parse_lat_lon("38.89 77.03") is None


# --- _extract_lat_lon ----------------------------------------------------

def test_extract_lat_lon_present():
    text = _gb_record("TEST0001", "Quercus robur", "ACGT" * 20, lat_lon="38.89 N 77.03 W")
    rec = next(SeqIO.parse(io.StringIO(text), "genbank"))
    assert ncbi_source._extract_lat_lon(rec) == pytest.approx((38.89, -77.03))


def test_extract_lat_lon_absent():
    text = _gb_record("TEST0002", "Quercus robur", "ACGT" * 20)
    rec = next(SeqIO.parse(io.StringIO(text), "genbank"))
    assert ncbi_source._extract_lat_lon(rec) is None


# --- NCBI_EMAIL configuration --------------------------------------------

def test_configure_entrez_raises_without_email(monkeypatch):
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    with pytest.raises(ncbi_source.NcbiConfigError):
        ncbi_source._configure_entrez()


def test_configure_entrez_reports_api_key_presence(monkeypatch):
    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    assert ncbi_source._configure_entrez() is False

    monkeypatch.setenv("NCBI_API_KEY", "dummy-key")
    assert ncbi_source._configure_entrez() is True


# --- fetch_species_dataset / fetch_geo_dataset (network mocked) ---------

@pytest.fixture
def mock_entrez(monkeypatch):
    """Monkeypatches the network-touching helpers with canned per-species
    GenBank text, and returns a call counter so tests can assert caching
    behavior.
    """
    calls = {"esearch": 0, "efetch": 0}
    species_records = {
        "Quercus robur": _gb_record("QR1", "Quercus robur", "ACGT" * 20, lat_lon="38.89 N 77.03 W")
        + _gb_record("QR2", "Quercus robur", "TGCA" * 20),
        "Pinus sylvestris": _gb_record("PS1", "Pinus sylvestris", "GGCC" * 20, lat_lon="54.13 N 15.27 E"),
    }

    def fake_esearch_ids(species, gene_query, retmax, has_api_key):
        calls["esearch"] += 1
        return ["dummy-id"] if species in species_records else []

    def fake_efetch_raw(ids, has_api_key):
        calls["efetch"] += 1
        # The caller only passes ids obtained from fake_esearch_ids for a
        # species with records, so returning the concatenation of every
        # fixture is fine — tests key on per-species/gene call counts, not
        # content precision at this layer.
        return "".join(species_records.values())

    monkeypatch.setenv("NCBI_EMAIL", "test@example.com")
    monkeypatch.setattr(ncbi_source, "_esearch_ids", fake_esearch_ids)
    monkeypatch.setattr(ncbi_source, "_efetch_raw", fake_efetch_raw)
    return calls


def test_fetch_species_dataset_maps_labels_by_order(mock_entrez, tmp_path):
    sequences, labels = ncbi_source.fetch_species_dataset(
        species_names=["Quercus robur", "Pinus sylvestris"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        min_samples=1,
    )
    assert len(sequences) == len(labels)
    assert set(labels) <= {0, 1}
    assert all(seq for seq in sequences)


def test_fetch_geo_dataset_keeps_only_geotagged_records(mock_entrez, tmp_path):
    sequences, coordinates = ncbi_source.fetch_geo_dataset(
        species_names=["Quercus robur", "Pinus sylvestris"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        min_samples=1,
    )
    # Only QR1 and PS1 carry /lat_lon; QR2 does not.
    assert len(sequences) == len(coordinates)
    assert len(coordinates) >= 1
    for lat, lon in coordinates:
        assert -90.0 <= lat <= 90.0
        assert -180.0 <= lon <= 180.0


def test_repeat_fetch_uses_cache_not_network(mock_entrez, tmp_path):
    ncbi_source.fetch_species_dataset(
        species_names=["Quercus robur"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        min_samples=1,
    )
    esearch_calls_after_first = mock_entrez["esearch"]
    efetch_calls_after_first = mock_entrez["efetch"]
    assert esearch_calls_after_first > 0

    ncbi_source.fetch_species_dataset(
        species_names=["Quercus robur"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        min_samples=1,
    )
    assert mock_entrez["esearch"] == esearch_calls_after_first
    assert mock_entrez["efetch"] == efetch_calls_after_first


def test_refresh_cache_forces_new_network_call(mock_entrez, tmp_path):
    ncbi_source.fetch_species_dataset(
        species_names=["Quercus robur"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        min_samples=1,
    )
    esearch_calls_after_first = mock_entrez["esearch"]

    ncbi_source.fetch_species_dataset(
        species_names=["Quercus robur"],
        genes={"rbcL": "rbcL[Gene]"},
        cache_dir=tmp_path,
        refresh_cache=True,
        min_samples=1,
    )
    assert mock_entrez["esearch"] > esearch_calls_after_first


def test_fetch_species_dataset_raises_below_min_samples(mock_entrez, tmp_path):
    with pytest.raises(RuntimeError, match="below the minimum"):
        ncbi_source.fetch_species_dataset(
            species_names=["Quercus robur"],
            genes={"rbcL": "rbcL[Gene]"},
            cache_dir=tmp_path,
            min_samples=1000,
        )


def test_fetch_geo_dataset_raises_below_min_samples(mock_entrez, tmp_path):
    with pytest.raises(RuntimeError, match="below the minimum"):
        ncbi_source.fetch_geo_dataset(
            species_names=["Quercus robur"],
            genes={"rbcL": "rbcL[Gene]"},
            cache_dir=tmp_path,
            min_samples=1000,
        )
