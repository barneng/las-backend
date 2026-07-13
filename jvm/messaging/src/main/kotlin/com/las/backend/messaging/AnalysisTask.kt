package com.las.backend.messaging

import kotlinx.serialization.Serializable

/** Which raw genomic text format an uploaded file was sniffed/declared as. */
@Serializable
enum class SequenceFormat {
    FASTA,
    FASTQ
}

/**
 * The message body published to [NatsTopology.ANALYSIS_STREAM] / consumed by :worker's
 * `JobConsumer`. [blobKey] is a pointer into a [BlobStore] rather than the raw bytes themselves —
 * JetStream messages should stay small, and this mirrors what a NATS-based consumer would receive
 * in production (e.g. an S3 key) rather than the file itself.
 */
@Serializable
data class AnalysisTask(
    val jobId: String,
    val blobKey: String,
    val format: SequenceFormat
)
