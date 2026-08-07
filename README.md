# L.A.S. Backend

Modular tree-DNA analysis pipeline. Ingests FASTA/FASTQ sequences and runs them
through a decoupled, cloud-native pipeline to determine **species identification**
(categorical) and **geographic provenance** (spatial regression to a projected
GPS coordinate).

> This is the discovery-phase repository while the architecture is worked out.
> See [`CLAUDE.md`](CLAUDE.md) for the full target-architecture brief.

## Architecture at a glance

```
  Ktor API  ──publish AnalysisTask──▶  NATS JetStream  ──pull──▶  Worker
 (:api)                              (stream + KV store)         (:worker)
    │                                       ▲                        │
    └──────── write job status ─────────────┴──── ONNX inference ────┘
```

The API accepts a sequence upload, stores the raw blob, creates a job, and
publishes a task to NATS JetStream. A worker consumes the task via a durable
pull consumer, runs QC + feature extraction + ONNX species prediction + ONNX
provenance regression, and writes the result back to the NATS Key-Value
store, which the API polls.

## Repository layout

| Path | What it is |
|---|---|
| `jvm/` | The Gradle (Kotlin DSL) multi-module project — **the Gradle root**. Run `./gradlew` from here. |
| `python/training/` | Offline Python model training; exports the ONNX artifact consumed by `:inference`. |
| `CLAUDE.md` | Target-architecture brief. |

### JVM modules (`jvm/`)

| Module | Type | Purpose |
|---|---|---|
| `:pipeline` | library | Sequence reading, QC/normalization, and k-mer feature extraction. |
| `:inference` | library | ONNX Runtime-backed species/provenance prediction contracts + implementations. Holds the `.onnx` model resource. |
| `:messaging` | library | NATS JetStream job-state contracts, work-queue dispatch, and blob storage. |
| `:api` | application | Ktor HTTP gateway — ingest uploads, poll job progress. |
| `:worker` | application | Consumes `AnalysisTask`s from JetStream and runs the pipeline. |

Dependency graph: `:api → :messaging`; `:worker → :messaging, :pipeline, :inference`.
`:messaging` intentionally does **not** depend on `:pipeline`/`:inference`, so `:api`
does not pull in ONNX Runtime.

## Quick start (Docker Compose)

The fastest way to run the whole stack locally — NATS JetStream, the API, and the
worker — needs only Docker installed:

```bash
docker compose up --build
```

This builds the `:api` and `:worker` images (multi-stage, from `jvm/Dockerfile`),
starts a NATS JetStream server, waits for it to become healthy, then launches both
services wired to it. The API is exposed on `http://localhost:8080`.

- API and worker share a `blobs` named volume mounted at `/data/blobs`, so a blob
  written by the API is visible to the worker (both get `BLOB_DIR=/data/blobs`).
- Override the host API port by copying `.env.example` to `.env` and setting
  `API_PORT`.
- Tear down (and drop the blob volume) with `docker compose down -v`.

Once it's up, jump to [Trying it end-to-end](#trying-it-end-to-end).

## Prerequisites

For the Docker Compose flow above, all you need is **Docker** (with Compose v2).

To build and run natively instead:

- **JDK 21** (the build pins a Java 21 toolchain).
- **NATS server with JetStream** for running the app and integration tests. Install
  the `nats-server` binary and start it with JetStream enabled:
  ```bash
  nats-server -js
  ```
- **Python 3.9+** (only for retraining the model under `python/training/`).

Gradle itself is provided via the wrapper (`jvm/gradlew`, Gradle 9.3.0) — no local
Gradle install required.

## Building

All Gradle commands run from the `jvm/` directory:

```bash
cd jvm
./gradlew build      # assemble + test all modules
./gradlew check      # verification tasks (includes tests)
```

## Running the services natively

Prefer [Docker Compose](#quick-start-docker-compose) for a one-command start. To
run without containers: both services read configuration from environment
variables (there is no config file). Start a NATS JetStream server first, then run
each service in its own terminal. Both idempotently create the JetStream stream +
KV bucket on startup.

```bash
# terminal 1 — NATS
nats-server -js

# terminal 2 — worker
cd jvm && ./gradlew :worker:run

# terminal 3 — API
cd jvm && ./gradlew :api:run
```

### Trying it end-to-end

```bash
# Submit a sequence (format is sniffed from the leading '>' / '@', or pass ?format=)
curl -s -XPOST "http://localhost:8080/api/v1/jobs" \
  --data-binary @sample.fasta -D -

# The response is 202 with a Location header. Poll it:
curl -s "http://localhost:8080/api/v1/jobs/{id}"
# Each completed result carries both predictions: speciesName/confidence (Path A) and
# provenanceLatitude/provenanceLongitude/provenanceConfidence (Path B).

# Liveness + NATS connectivity:
curl -s "http://localhost:8080/health"
```

### Configuration

| Variable | Used by | Default | Notes |
|---|---|---|---|
| `NATS_URL` | api, worker | `nats://localhost:4222` | NATS server URL. |
| `PORT` | api | `8080` | HTTP listen port. |
| `BLOB_DIR` | api, worker | fresh temp dir | Filesystem dir for the local blob store. **On a single host, give `:api` and `:worker` the *same* `BLOB_DIR`** so a blob written by the API is visible to the worker. |

> `LocalFsBlobStore` (filesystem) and the NATS KV job store are the current
> stand-ins for the eventual S3 + PostgreSQL/PostGIS backends described in
> `CLAUDE.md`. Those are not implemented yet.

NATS topology (auto-created on startup): stream `ANALYSIS_JOBS`, subject
`analysis.job.submit`, KV bucket `JOB_STATUS`, worker durable consumer
`analysis-workers`.

## Running the tests

```bash
cd jvm
./gradlew test                 # all modules
./gradlew :messaging:test      # a single module
./gradlew :api:test :worker:test :inference:test :pipeline:test
```

Tests use JUnit 5 + `kotlin.test`. There is **no separate integration source set**;
integration tests live alongside unit tests and connect to a *real* NATS server at
`NATS_URL`. They **auto-skip** (via JUnit `Assumptions`) when no server is reachable,
so `./gradlew build` passes with nothing running.

To actually exercise the integration tests (`NatsIntegrationTest`,
`JobConsumerIntegrationTest`), start NATS first:

```bash
nats-server -js &
cd jvm && ./gradlew test
```

## Python training (offline)

Regenerates the ONNX model artifacts consumed by `:inference`, one per prediction path.
Data source defaults to **synthetic** generation but can be switched to real NCBI
GenBank sequences with `--data-source ncbi`; `kmer.py` is written to match the JVM
`KmerFeatureExtractor` bit-for-bit and is shared by both paths.

```bash
cd python/training
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Path A — species classification (tree_species_model.onnx)
.venv/bin/python train.py           # or flow.py for the Prefect-orchestrated, parity-gated version

# Path B — geographic provenance regression (tree_provenance_model.onnx)
.venv/bin/python train_spatial.py   # or flow_spatial.py for the Prefect-orchestrated, parity-gated version

# Real data instead of synthetic (requires NCBI_EMAIL env var — see python/training/README.md):
.venv/bin/python train.py --data-source ncbi
.venv/bin/python train_spatial.py --data-source ncbi

.venv/bin/python -m pytest          # feature-parity + regression tests, incl. test_ncbi_source.py
```

See [`python/training/README.md`](python/training/README.md) for the full breakdown of
both pipelines, including the synthetic provenance regions and why Path B's regressor
(`RandomForestRegressor`) differs from Path A's (`LogisticRegression`).
