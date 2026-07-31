package com.las.backend.messaging

import kotlinx.serialization.Serializable

/**
 * Lifecycle states for an analysis job. A job always progresses
 * PENDING -> RUNNING -> (COMPLETED | FAILED).
 */
@Serializable
enum class JobStatus {
    PENDING,
    RUNNING,
    COMPLETED,
    FAILED
}

/**
 * The per-sequence outcome of running Path A (species classification) and Path B (geographic
 * provenance regression) on one DNA record. The provenance fields are nullable/defaulted so
 * existing JSON (and any deployment that only runs Path A) still round-trips unchanged.
 */
@Serializable
data class SequenceResult(
    val sequenceId: String,
    val speciesName: String,
    val confidence: Float,
    val provenanceLatitude: Double? = null,
    val provenanceLongitude: Double? = null,
    val provenanceConfidence: Float? = null
)

/**
 * Server-side state for a single analysis job. This is the value type owned by [JobStore]; it
 * deliberately contains no Ktor- or in-memory-specific types so the exact same shape is
 * JSON-serialized into the NATS `JOB_STATUS` Key-Value bucket by [NatsKvJobStore] without change.
 */
@Serializable
data class Job(
    val id: String,
    val status: JobStatus = JobStatus.PENDING,
    val sequencesProcessed: Int = 0,
    val totalSequences: Int? = null,
    val results: List<SequenceResult> = emptyList(),
    val error: String? = null
)
