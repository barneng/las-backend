package com.las.backend.api

import com.las.backend.messaging.AnalysisDispatcher
import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.BlobStore
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.JobStore
import com.las.backend.messaging.SequenceFormat
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.call
import io.ktor.server.request.receiveChannel
import io.ktor.server.response.header
import io.ktor.server.response.respond
import io.ktor.server.routing.Routing
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.route
import io.ktor.utils.io.jvm.javaio.toInputStream
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.UUID

/** GET /health — liveness check, unversioned; also reports NATS connectivity. */
fun Routing.healthRoute(natsHealthy: () -> Boolean) {
    get("/health") {
        val healthy = natsHealthy()
        call.respond(
            if (healthy) HttpStatusCode.OK else HttpStatusCode.ServiceUnavailable,
            HealthResponse(status = if (healthy) "ok" else "degraded", nats = if (healthy) "ok" else "unreachable")
        )
    }
}

/**
 * POST /api/v1/jobs and GET /api/v1/jobs/{id}. The POST handler streams the request body
 * straight into the [BlobStore] (never buffering the whole upload as a String/ByteArray), records
 * a PENDING [com.las.backend.messaging.Job] in the [JobStore], publishes an [AnalysisTask] via the
 * [AnalysisDispatcher], and returns 202 Accepted immediately — it never runs the pipeline inline;
 * a :worker pod picks the task up from JetStream.
 */
fun Routing.jobRoutes(jobStore: JobStore, blobStore: BlobStore, dispatcher: AnalysisDispatcher) {
    route("/api/v1/jobs") {
        post {
            val jobId = UUID.randomUUID().toString()
            val blobKey = "$jobId.seq"

            withContext(Dispatchers.IO) {
                try {
                    blobStore.put(blobKey, call.receiveChannel().toInputStream())
                } catch (e: Exception) {
                    blobStore.delete(blobKey)
                    throw e
                }

                val format = parseFormatParam(call.request.queryParameters["format"])
                    ?: sniffFormat(blobStore, blobKey)
                if (format == null) {
                    blobStore.delete(blobKey)
                    call.respond(
                        HttpStatusCode.BadRequest,
                        ErrorResponse(
                            "Unable to determine FASTA/FASTQ format; pass ?format=fasta|fastq or " +
                                "ensure the body starts with '>' (FASTA) or '@' (FASTQ)."
                        )
                    )
                    return@withContext
                }

                jobStore.create(jobId)
                dispatcher.submit(AnalysisTask(jobId = jobId, blobKey = blobKey, format = format))

                val pollUrl = "/api/v1/jobs/$jobId"
                call.response.header(HttpHeaders.Location, pollUrl)
                call.respond(HttpStatusCode.Accepted, JobSubmissionResponse(jobId, JobStatus.PENDING, pollUrl))
            }
        }

        get("{id}") {
            val id = call.parameters["id"]
            if (id == null) {
                call.respond(HttpStatusCode.BadRequest, ErrorResponse("Missing job id"))
                return@get
            }

            val job = withContext(Dispatchers.IO) { jobStore.get(id) }
            if (job == null) {
                call.respond(HttpStatusCode.NotFound, ErrorResponse("Unknown job: $id"))
                return@get
            }

            call.respond(job.toResponse())
        }
    }
}

private fun parseFormatParam(value: String?): SequenceFormat? = when (value?.trim()?.lowercase()) {
    "fasta" -> SequenceFormat.FASTA
    "fastq" -> SequenceFormat.FASTQ
    else -> null
}

/** Sniffs FASTA ('>') vs FASTQ ('@') from the first non-whitespace byte of the stored blob. */
private fun sniffFormat(blobStore: BlobStore, key: String): SequenceFormat? {
    blobStore.openStream(key).use { input ->
        var next = input.read()
        while (next != -1 && Character.isWhitespace(next)) {
            next = input.read()
        }
        if (next == -1) return null
        return when (next.toChar()) {
            '>' -> SequenceFormat.FASTA
            '@' -> SequenceFormat.FASTQ
            else -> null
        }
    }
}
