"""Python-only validation: does real nuclear-SNP genotype data (FORGENIUS)
predict geographic provenance better than the current k-mer-composition
approach?

This is deliberately a standalone script, NOT wired into
`train_spatial.py`/`flow_spatial.py`. Two reasons:

  1. SNP genotypes are per-species (each species has its own private set of
     SNP loci from its own genome/probe panel) — there is no shared feature
     space to pool across species the way `kmer_vector` pools k-mer
     composition across all 4 species today. A real integration would need
     4 separate per-species models, not one pooled model.
  2. FORGENIUS has zero Polish samples for any of the 4 target species (see
     `forgenius_source.py`'s module docstring) — it doesn't close the gap
     the project is separately pursuing, so this is a research question
     ("is genotype-based provenance modeling worth building toward"), not a
     production data source yet.

Usage:
    .venv/bin/python forgenius_validate.py
    .venv/bin/python forgenius_validate.py --species "Pinus sylvestris"
    .venv/bin/python forgenius_validate.py --table-s1-path /path/to/table_s1_gcu.xlsx

Requires Table S1 (the paper's GCU-to-coordinate lookup) downloaded manually
first — see forgenius_source.py's module docstring for why it can't be
fetched automatically.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import forgenius_source
from synth_data import SPECIES_NAMES
from train_spatial import haversine_km

SEED = 42
N_ESTIMATORS = 300
MAX_DEPTH = 8


def validate_species(
    species: str,
    table_s1_path,
    cache_dir,
    max_snps: int,
    min_maf: float,
    refresh_cache: bool,
) -> dict[str, Any]:
    X, coordinates, sample_ids = forgenius_source.fetch_genotype_dataset(
        species,
        table_s1_path=table_s1_path,
        cache_dir=cache_dir,
        max_snps=max_snps,
        min_maf=min_maf,
        refresh_cache=refresh_cache,
    )
    y = np.array(coordinates, dtype=np.float64)
    n_gcus = len({forgenius_source.extract_gcu_code(s) for s in sample_ids})

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

    reg = RandomForestRegressor(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=SEED, n_jobs=-1)
    reg.fit(X_train, y_train)
    test_preds = reg.predict(X_test)

    test_mae = mean_absolute_error(y_test, test_preds, multioutput="raw_values")
    baseline_pred = np.tile(y_train.mean(axis=0), (y_test.shape[0], 1))
    baseline_km = haversine_km(y_test, baseline_pred)
    test_km = haversine_km(y_test, test_preds)

    return {
        "species": species,
        "n_samples": X.shape[0],
        "n_gcus": n_gcus,
        "n_snps": X.shape[1],
        "test_mae_lat_deg": float(test_mae[0]),
        "test_mae_lon_deg": float(test_mae[1]),
        "test_mean_error_km": float(test_km.mean()),
        "baseline_mean_error_km": float(baseline_km.mean()),
    }


def _print_report(result: dict[str, Any]) -> None:
    improvement = 100.0 * (1.0 - result["test_mean_error_km"] / result["baseline_mean_error_km"])
    print(f"\n=== {result['species']} ===")
    print(f"Samples: {result['n_samples']} across {result['n_gcus']} GCUs, {result['n_snps']} SNP loci used")
    print(f"Test MAE: lat={result['test_mae_lat_deg']:.4f} deg, lon={result['test_mae_lon_deg']:.4f} deg")
    print(
        f"Test mean haversine error: {result['test_mean_error_km']:.1f} km "
        f"(mean-coordinate baseline: {result['baseline_mean_error_km']:.1f} km, "
        f"{improvement:+.1f}% vs baseline)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate whether FORGENIUS SNP genotypes predict provenance better than k-mer composition."
    )
    parser.add_argument("--species", action="append", choices=SPECIES_NAMES, help="Repeatable. Default: all 4.")
    parser.add_argument("--table-s1-path", default=str(forgenius_source.DEFAULT_TABLE_S1_PATH))
    parser.add_argument("--cache-dir", default=str(forgenius_source.DEFAULT_CACHE_DIR))
    parser.add_argument("--max-snps", type=int, default=2000)
    parser.add_argument("--min-maf", type=float, default=0.1)
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    species_list = args.species or SPECIES_NAMES
    results = []
    for species in species_list:
        try:
            result = validate_species(
                species,
                table_s1_path=args.table_s1_path,
                cache_dir=args.cache_dir,
                max_snps=args.max_snps,
                min_maf=args.min_maf,
                refresh_cache=args.refresh_cache,
            )
        except Exception as exc:
            print(f"\n=== {species} FAILED: {exc} ===")
            continue
        _print_report(result)
        results.append(result)

    if len(results) > 1:
        print("\n=== Summary across species ===")
        header = f"{'Species':<20} {'Samples':>8} {'GCUs':>6} {'SNPs':>6} {'Test km':>10} {'Baseline km':>12} {'Improvement':>12}"
        print(header)
        for r in results:
            improvement = 100.0 * (1.0 - r["test_mean_error_km"] / r["baseline_mean_error_km"])
            print(
                f"{r['species']:<20} {r['n_samples']:>8} {r['n_gcus']:>6} {r['n_snps']:>6} "
                f"{r['test_mean_error_km']:>10.1f} {r['baseline_mean_error_km']:>12.1f} {improvement:>11.1f}%"
            )


if __name__ == "__main__":
    main()
