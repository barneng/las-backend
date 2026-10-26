# Training (Python, offline)

This directory is the **Python offline training phase** described in the
project brief: models are developed offline against representative data
and compiled to ONNX for the Kotlin production inference workers to load
and execute natively via the ONNX Runtime Java API. It is intentionally
kept separate from the Kotlin production code under `jvm/` — no Python
code ships to production, only the resulting `.onnx` artifact.

This trains both prediction paths from the project brief. Data can come from either
a synthetic in-process generator (the default, for fast iteration without network
access) or real NCBI GenBank sequences (chloroplast/nuclear marker regions) via
`--data-source ncbi` — see the "Real data (NCBI GenBank)" section below:

- **Path A: Species Identification** (categorical classification) — `train.py` /
  `flow.py`, documented below.
- **Path B: Geographic Provenance** (spatial regression to a projected GPS
  coordinate) — `train_spatial.py` / `flow_spatial.py`, documented in its own
  section near the end of this file.

Both paths share the same featurization contract (`kmer.py`) and QC step
(`train.run_qc`), so everything below about those two is common to both — the
per-path sections cover only what differs (the synthetic generator, the model
type, and the ONNX signature).

## Setup

```bash
cd training
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Verified against Python 3.9 with scikit-learn 1.6.1, skl2onnx 1.20.0,
onnx 1.19.1, onnxruntime 1.19.2, numpy 2.0.2, and biopython 1.85 (see
`requirements.txt` for exact pins).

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
6. Overwrite `../../jvm/inference/src/main/resources/models/tree_species_model.onnx`
   (resolved robustly relative to this file's location, not the CWD) with
   the newly trained model and print its final byte size.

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
`jvm/inference/src/main/kotlin/com/las/backend/inference/OnnxSpeciesPredictor.kt`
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
`jvm/pipeline/src/main/kotlin/com/las/backend/pipeline/KmerFeatureExtractor.kt`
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

## Prefect-orchestrated training flow

`flow.py` wraps the same training logic (now refactored into discrete step
functions in `train.py`: `generate_data`, `run_qc`, `featurize`,
`train_model`, `export_onnx`, `validate_onnx`) in a Prefect flow, to prove
the training -> inference lifecycle end-to-end with an explicit
parity-gate before anything is published.

Run it with:

```bash
.venv/bin/python flow.py
```

Pipeline stages (each a Prefect `@task`):

1. **generate** — synthesize the labeled dataset (`train.generate_data`).
2. **qc** — NEW quality-control step (`train.run_qc`): discards sequences
   shorter than `MIN_SEQUENCE_LENGTH` or with more than
   `MAX_NON_ACGT_FRACTION` non-ACGT characters. Returns a small report
   (kept/dropped counts and reasons) that ends up in the published
   manifest.
3. **featurize** — k-mer vectorize via `kmer.kmer_vector` (unchanged).
4. **train** — stratified train/test split + `LogisticRegression` fit;
   returns train/test accuracy and a per-class report.
5. **export** — compile to ONNX (`skl2onnx`, `zipmap=False`, opset 15) and
   write it to `jvm/inference/src/main/resources/models/tree_species_model.onnx`
   (resolved robustly via `Path(__file__).resolve()`, not the CWD).
6. **parity_validate** — the hard gate: re-checks the k-mer golden vector
   for `"ACGACG"` at k=3 (must be all-zero except idx6=0.5, idx24=0.25,
   idx33=0.25, mirroring `KmerFeatureExtractorTest.kt`), runs the full
   `pytest test_kmer.py` suite as a subprocess, and checks ONNX-vs-sklearn
   prediction agreement. **If either the golden-vector check or the pytest
   suite fails, the flow raises and `publish` never runs** — the
   previously-deployed model under `jvm/inference` is left untouched.
7. **publish** — writes a sibling `model_manifest.json` next to the `.onnx`
   file, containing the model filename, its SHA-256, train/test accuracy,
   the label order, `feature_dim` (64), `k` (3), `n_per_class`, `seed`, the
   QC report, the parity-check results, and a UTC timestamp.

Note that `train.py` still works standalone (`python train.py` runs the
same steps via a plain `main()`, without Prefect) — `flow.py` is an
orchestration layer on top, not a replacement.

## Synthetic data

By default, `synth_data.py` generates a stand-in dataset: each species draws
sequences from a slightly tilted per-species nucleotide composition
(deliberately close to uniform, so the classes are learnable but not
trivially separable) plus occasional species-specific short motifs injected
at random positions. Generation is deterministic given a seed.

## Real data (NCBI GenBank)

`ncbi_source.py` fetches real DNA sequences from NCBI GenBank via the Entrez
API, as a drop-in alternative to the synthetic generators — pass
`--data-source ncbi` to any of the four entrypoints below. `train.py` /
`train_spatial.py`'s QC/featurize/train/export/validate steps are unchanged
either way; only the data-generation step differs.

```bash
export NCBI_EMAIL="you@example.com"   # required — see below
# export NCBI_API_KEY="..."           # optional — raises the rate limit

.venv/bin/python train.py --data-source ncbi              # Path A, no Prefect
.venv/bin/python flow.py --data-source ncbi                # Path A, Prefect-orchestrated
.venv/bin/python train_spatial.py --data-source ncbi       # Path B, no Prefect
.venv/bin/python flow_spatial.py --data-source ncbi         # Path B, Prefect-orchestrated

# Other flags (all optional):
#   --n-per-class / --n-per-region N   per-species fetch cap (default 750;
#                                       real availability is usually lower)
#   --refresh-cache                    force re-fetch, bypassing the local cache
```

**Setup**: NCBI's usage policy requires a contact email on every Entrez
request, so `NCBI_EMAIL` must be set or `ncbi_source.py` raises immediately
(`NcbiConfigError`) rather than silently using a hardcoded address. An
optional `NCBI_API_KEY` raises the rate limit from 3 req/s to 10 req/s.

**What it fetches**: for each of the four species in `synth_data.SPECIES_NAMES`,
queries NCBI's `nucleotide` database for the three marker genes named in the
project brief — `rbcL`, `matK` (chloroplast), and ITS (nuclear, matched via
free-text search since it isn't reliably tagged via GenBank's `[Gene]`
field). A live check while building this found roughly 100–200 usable
records per species (well under the synthetic default of 750/class, but
enough to train a real first-pass model) — `fetch_species_dataset` raises a
clear error if the total falls below a minimum sample count rather than
silently training on too little data.

**Caching**: raw fetched GenBank text is cached at
`python/training/data/ncbi_cache/<species>_<gene>.gb` (gitignored) — repeat
runs reuse it instead of re-hitting NCBI. The cache key doesn't encode the
fetch cap, so raising `--n-per-class` on a later run won't pull more records
until you pass `--refresh-cache`.

**Path B (provenance) caveat**: only a minority of GenBank nucleotide
records carry a `/lat_lon` collection-site qualifier, so
`fetch_geo_dataset`'s yield is small relative to the full record count (a
live check found ~130 geo-tagged records total across all four species —
enough to clear the minimum-sample guard, but far from a curated regional
survey). Coverage is *not* US-only: it spans the UK, continental Europe, and
several points inside Poland (including some in the Białowieża Forest
area), alongside North America and Asia. It's a genuine improvement over
synthetic data, but not yet a substitute for the dedicated Polish/European
provenance data the project is separately sourcing — `flow_spatial.py`'s
published manifest carries this caveat forward explicitly in its
`data_provenance.note` field whenever `--data-source ncbi` is used, so the
caveat travels with the model artifact.

When real reference sequences become available from another source, swap
`ncbi_source.py`'s fetch functions (or add a new `source=` branch in
`generate_data()`) — `kmer.py` and the rest of `train.py`/`train_spatial.py`
do not need to change.

## Path B: Geographic Provenance (regression)

`train_spatial.py` (and its Prefect wrapper, `flow_spatial.py`) trains the
provenance regressor consumed by `:inference`'s `OnnxSpatialPredictor`
(`jvm/inference/src/main/resources/models/tree_provenance_model.onnx`).
Structurally it mirrors `train.py`/`flow.py` exactly — same
`generate → qc → featurize → train → export → parity_validate → publish`
shape — so this section only covers what's different.

```bash
.venv/bin/python train_spatial.py     # generate data → featurize → fit → export + validate ONNX
.venv/bin/python flow_spatial.py      # Prefect-orchestrated, parity-gated version
.venv/bin/python -m pytest test_spatial.py -v
```

### Synthetic provenance regions

`synth_geo_data.py` defines 5 named micro-regions (`REGION_NAMES` /
`REGION_CENTERS`), each a real-ish European tree-collection site (New Forest UK,
Fontainebleau FR, Black Forest DE, Białowieża PL, Southern Norway) spread several
degrees of latitude/longitude apart. Each region draws sequences from its own
tilted nucleotide composition and short injected motifs — the same generative
approach as `synth_data.py` — but the regression target is **continuous**: every
sequence's (latitude, longitude) label is its region's center plus Gaussian
jitter (`DEFAULT_JITTER_SIGMA_LAT`/`_LON`), so individuals within a region still
vary rather than collapsing onto one point per class.

The per-region composition tilt (`_DELTA = 0.08`) is larger than Path A's
(`0.035`): regressing a continuous coordinate from 5 widely-spaced, non-adjacent
regions needs a stronger signal than discrete 4-way classification does — at
Path A's tilt, a fitted regressor barely beat a "always predict the mean
coordinate" baseline.

### Why a `RandomForestRegressor`, not `LogisticRegression`/`Ridge`

Path A's classifier and a linear regressor (`Ridge`) were both tried for Path B;
`Ridge` plateaued barely above the mean-coordinate baseline regardless of
regularization strength — the discrete-cluster structure of 5 separated regions
isn't something a single linear map from k-mer composition to (lat, lon) can
exploit well. A shallow `RandomForestRegressor` (`N_ESTIMATORS = 200`,
`MAX_DEPTH = 4`) fits it cleanly with no train/test generalization gap
(`train_model`'s metrics), consistent with the project brief's steer toward tree
ensembles (Scikit-Learn/LightGBM) for genomic-marker models. It supports
multi-output regression natively — one `RandomForestRegressor` instance predicts
both `[latitude, longitude]` per call, so the exported ONNX graph has a single
float32 `[N, 2]` output, same as Path A's classifier has a single probability
tensor.

`export_onnx` passes `final_types` explicitly to `skl2onnx.to_onnx`: its
`RandomForestRegressor` converter mis-declares this multi-output shape as
`[N, 1]` even though the runtime output is correctly `[N, 2]`, which otherwise
makes ONNX Runtime log a shape-mismatch warning on every inference call.

### Model signature

- **Input**: `kmer_vector`, `float32`, shape `[batch, 64]` — identical to Path A.
- **Output**: `variable`, `float32`, shape `[batch, 2]` — `[latitude, longitude]`
  in decimal degrees (WGS84). No `zipmap`/label-tensor ambiguity to resolve on
  the Kotlin side, unlike Path A's classifier.

### Validation

Because the output is continuous, `validate_onnx` doesn't use Path A's exact
argmax-agreement check — instead it asserts the maximum absolute per-coordinate
difference between ONNX and sklearn predictions stays within a tight tolerance
(`atol=1e-3` degrees; observed agreement is ~1e-5 degrees). `flow_spatial.py`'s
`parity_validate` task gates publishing on this, plus the same k-mer
golden-vector check and `test_kmer.py` run Path A's gate uses (the featurization
contract is shared, so there's nothing provenance-specific to re-verify there).
The manifest (`provenance_model_manifest.json`) additionally reports train/test
MAE per axis (degrees) and mean haversine error (km) against a mean-coordinate
baseline, so a regression in model quality is visible at a glance.

## Experimental: nuclear-SNP provenance validation (FORGENIUS)

**This is a standalone research script, not wired into `train_spatial.py`/
`flow_spatial.py` — it does not affect the production provenance model.**

The project brief calls for Path B to eventually use real nuclear SNPs. Both
the synthetic generator and the NCBI GenBank real-data path (above) use
k-mer composition as a stand-in signal, which is weak for fine-grained
geography (the NCBI run only beat a mean-coordinate baseline by ~8%).
`forgenius_source.py` / `forgenius_validate.py` answer a narrower question:
**does real nuclear-SNP genotype data actually predict location better,
before investing in the much larger production integration this would
require?**

Data source: the [FORGENIUS project](https://doi.org/10.1111/1755-0998.70115)
(EU H2020, successor to GenTree) published real, quality-filtered SNP
genotypes for our 4 species, freely downloadable (CC BY 4.0, no login) from
[Figshare](https://doi.org/10.6084/m9.figshare.28741400).

**Two caveats, upfront:**

1. **No Polish coverage.** Checked directly against the VCF sample names —
   country coverage per species spans the UK, Ireland, Scandinavia, DACH,
   Iberia, Italy, Romania, and Turkey, but **zero Polish samples** in any of
   the 4 target species. This does not close the gap the project is
   separately pursuing via Polish organizations.
2. **Not production-ready even if it validates well.** SNP genotypes require
   a different Kotlin-side pipeline stage (targeted-locus alignment/
   genotyping against reference sequences) that doesn't exist today — this
   script only answers the Python-side modeling question.

### Setup

Requires one manual step: the paper's Table S1 (GCU code → country,
coordinates, altitude) is Open Access but its PMC download link sits behind
a bot-defense proof-of-work challenge that blocks scripted fetches. Download
it yourself via browser from the paper's Supporting Information
(`MEN-26-e70115-s008.xlsx`) and save it to
`python/training/data/forgenius_cache/table_s1_gcu.xlsx`.

### Run

```bash
# Start with the smallest VCF (Pinus sylvestris, ~6MB) for a fast feedback loop:
.venv/bin/python forgenius_validate.py --species "Pinus sylvestris"

# Then all 4 species (downloads VCFs up to ~300MB each on first run, cached after):
.venv/bin/python forgenius_validate.py

# Hold out whole stands (GCUs) instead of individual trees:
.venv/bin/python forgenius_validate.py --group-split
```

**Random vs. group split.** By default the script does a single random 75/25
split over individual trees, so trees from the same GCU land in both train
and test — it measures how well the model recognises *already-sampled*
populations (the reference-database lookup case). `--group-split` instead runs
5-fold `GroupKFold` over GCU codes, so every tree is scored by a model that
never saw any tree from its stand, and the baseline is recomputed per fold.
That's the honest estimate for stands missing from the reference set. Expect
the group-split numbers to be worse; the gap between the two is a rough
measure of how much the model relies on having sampled the exact stand.

Per species, this fetches/caches the FORGENIUS VCF (`forgenius_source.py`
caches to `data/forgenius_cache/`), keeps the top `--max-snps` (default
2000) biallelic sites by minor allele frequency (`--min-maf`, default 0.1;
MAF is read directly from the VCF's `AC`/`AN` INFO fields, not recomputed),
mean-imputes missing genotype calls, joins each sample's embedded GCU code
(e.g. `GBR00001_282`) to real coordinates via Table S1, and fits a
per-species `RandomForestRegressor` — reported the same way as the
production manifest (test MAE per axis, mean haversine error vs. a
mean-coordinate baseline), so results are directly comparable to the NCBI
run's numbers.

Note that genotype loci are per-species (each species has its own private
SNP panel) — unlike the k-mer approach, there's no shared feature space to
pool across species, so this trains 4 independent models, not one.
