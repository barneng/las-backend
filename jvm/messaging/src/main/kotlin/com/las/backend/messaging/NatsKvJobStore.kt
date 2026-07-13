package com.las.backend.messaging

import io.nats.client.KeyValue
import kotlinx.serialization.json.Json

/**
 * [JobStore] backed by a NATS Key-Value bucket (see [NatsTopology.JOB_STATUS_BUCKET]). Each [Job]
 * is JSON-encoded and stored under its id as the KV key.
 *
 * Judgment call: mutations here are a plain `get` followed by `put` (no compare-and-set on the KV
 * entry revision). That is safe for this system's actual write pattern — exactly one :worker
 * processes a given job at a time, and :api only ever calls [create] once per job before handing
 * it to the worker — but it is not safe against concurrent writers to the *same* job id. A
 * hardened production version would use `kv.update(key, value, expectedRevision)` and retry on
 * revision conflicts.
 */
class NatsKvJobStore(private val kv: KeyValue) : JobStore {

    private val json = Json { ignoreUnknownKeys = true; encodeDefaults = true }

    override fun create(id: String): Job {
        val job = Job(id = id)
        put(job)
        return job
    }

    override fun get(id: String): Job? {
        val entry = kv.get(id) ?: return null
        val bytes = entry.value ?: return null
        return json.decodeFromString(Job.serializer(), String(bytes, Charsets.UTF_8))
    }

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

    private fun put(job: Job) {
        val bytes = json.encodeToString(Job.serializer(), job).toByteArray(Charsets.UTF_8)
        kv.put(job.id, bytes)
    }

    @Synchronized
    private fun mutate(id: String, transform: (Job) -> Job): Job {
        val existing = get(id) ?: error("Unknown job: $id")
        val updated = transform(existing)
        put(updated)
        return updated
    }
}
