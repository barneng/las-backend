package com.las.backend.messaging

import java.io.InputStream

/**
 * Decoupling contract for reading/writing the raw uploaded FASTA/FASTQ bytes an [AnalysisTask]
 * points at via [AnalysisTask.blobKey]. [LocalFsBlobStore] is the local-dev/single-host
 * implementation; in production this is swapped, mechanically, for an S3-backed implementation
 * ([put] becomes `s3.putObject`, [openStream] becomes a ranged/streamed `s3.getObject`) with no
 * change to callers (:api's upload route, :worker's [AnalysisRunner]).
 */
interface BlobStore {
    /** Streams [input] to storage under [key], without buffering the whole payload in memory. */
    fun put(key: String, input: InputStream)

    /** Opens a lazily-read stream over the blob stored under [key]. */
    fun openStream(key: String): InputStream

    /** Deletes the blob stored under [key], if present. */
    fun delete(key: String)
}
