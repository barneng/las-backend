package com.las.backend.messaging

import java.util.concurrent.ConcurrentHashMap

/**
 * Decoupling contract for persisting and mutating [Job] state. Every mutation method returns the
 * resulting [Job] snapshot so callers (routes, the worker) never need to reach past this
 * interface into a concrete storage mechanism.
 *
 * [InMemoryJobStore] is a placeholder for local development and tests. [NatsKvJobStore] is the
 * production implementation, backed by the NATS `JOB_STATUS` Key-Value bucket: each mutation
 * becomes a `kv.get`-then-`kv.put` round trip, and [get] becomes a `kv.get` + JSON decode. Nothing
 * above this interface needs to change between the two.
 */
interface JobStore {
    /** Creates a brand-new job in [JobStatus.PENDING] with the given id. */
    fun create(id: String): Job

    /** Looks up a job by id, or null if unknown. */
    fun get(id: String): Job?

    /** Transitions a job to a new [JobStatus]. */
    fun updateStatus(id: String, status: JobStatus): Job

    /** Records how many sequences have been processed so far (and, optionally, the final total). */
    fun recordProgress(id: String, sequencesProcessed: Int, totalSequences: Int? = null): Job

    /** Appends one more per-sequence prediction result to the job. */
    fun appendResult(id: String, result: SequenceResult): Job

    /** Marks a job [JobStatus.FAILED] with a human-readable error message. */
    fun fail(id: String, error: String): Job
}

/**
 * Thread-safe, process-local [JobStore] backed by a [ConcurrentHashMap]. Suitable for a single
 * process / local development / tests; not durable and not shared across replicas.
 */
class InMemoryJobStore : JobStore {

    private val jobs = ConcurrentHashMap<String, Job>()

    override fun create(id: String): Job {
        val job = Job(id = id)
        jobs[id] = job
        return job
    }

    override fun get(id: String): Job? = jobs[id]

    override fun updateStatus(id: String, status: JobStatus): Job =
        mutate(id) { it.copy(status = status) }

    override fun recordProgress(id: String, sequencesProcessed: Int, totalSequences: Int?): Job =
        mutate(id) {
            it.copy(
                sequencesProcessed = sequencesProcessed,
                totalSequences = totalSequences ?: it.totalSequences
            )
        }

    override fun appendResult(id: String, result: SequenceResult): Job =
        mutate(id) { it.copy(results = it.results + result) }

    override fun fail(id: String, error: String): Job =
        mutate(id) { it.copy(status = JobStatus.FAILED, error = error) }

    private fun mutate(id: String, transform: (Job) -> Job): Job =
        jobs.compute(id) { _, existing ->
            transform(requireNotNull(existing) { "Unknown job: $id" })
        } ?: error("Unknown job: $id")
}
