package com.las.backend.api

import com.las.backend.messaging.Job
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.SequenceResult
import kotlinx.serialization.Serializable

/** Response for POST /api/v1/jobs: 202 Accepted body pointing the caller at the poll URL. */
@Serializable
data class JobSubmissionResponse(
    val jobId: String,
    val status: JobStatus,
    val pollUrl: String
)

/** Response for GET /api/v1/jobs/{id}. */
@Serializable
data class JobStatusResponse(
    val id: String,
    val status: JobStatus,
    val sequencesProcessed: Int,
    val totalSequences: Int?,
    val results: List<SequenceResult>,
    val error: String?
)

fun Job.toResponse(): JobStatusResponse = JobStatusResponse(
    id = id,
    status = status,
    sequencesProcessed = sequencesProcessed,
    totalSequences = totalSequences,
    results = results,
    error = error
)

@Serializable
data class ErrorResponse(val message: String)

@Serializable
data class HealthResponse(val status: String = "ok", val nats: String = "ok")
