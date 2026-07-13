package com.las.backend.messaging

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertNull
import kotlin.test.assertTrue

class InMemoryJobStoreTest {

    @Test
    fun `create returns a PENDING job with the given id`() {
        val store = InMemoryJobStore()
        val job = store.create("job-1")

        assertEquals("job-1", job.id)
        assertEquals(JobStatus.PENDING, job.status)
        assertEquals(0, job.sequencesProcessed)
        assertNull(job.totalSequences)
        assertTrue(job.results.isEmpty())
        assertNull(job.error)
    }

    @Test
    fun `get on unknown id returns null`() {
        val store = InMemoryJobStore()
        assertNull(store.get("does-not-exist"))
    }

    @Test
    fun `updateStatus mutates and persists on next get`() {
        val store = InMemoryJobStore()
        store.create("job-1")

        val updated = store.updateStatus("job-1", JobStatus.RUNNING)
        assertEquals(JobStatus.RUNNING, updated.status)

        val fetched = store.get("job-1")
        assertEquals(JobStatus.RUNNING, fetched?.status)
    }

    @Test
    fun `recordProgress updates sequencesProcessed and optionally totalSequences`() {
        val store = InMemoryJobStore()
        store.create("job-1")

        store.recordProgress("job-1", sequencesProcessed = 2)
        var job = store.get("job-1")!!
        assertEquals(2, job.sequencesProcessed)
        assertNull(job.totalSequences)

        store.recordProgress("job-1", sequencesProcessed = 5, totalSequences = 5)
        job = store.get("job-1")!!
        assertEquals(5, job.sequencesProcessed)
        assertEquals(5, job.totalSequences)
    }

    @Test
    fun `recordProgress preserves previously recorded totalSequences when not overridden`() {
        val store = InMemoryJobStore()
        store.create("job-1")
        store.recordProgress("job-1", sequencesProcessed = 3, totalSequences = 10)

        store.recordProgress("job-1", sequencesProcessed = 4)
        val job = store.get("job-1")!!
        assertEquals(4, job.sequencesProcessed)
        assertEquals(10, job.totalSequences)
    }

    @Test
    fun `appendResult accumulates results and persists on next get`() {
        val store = InMemoryJobStore()
        store.create("job-1")

        store.appendResult("job-1", SequenceResult("seq1", "Quercus robur", 0.9f))
        store.appendResult("job-1", SequenceResult("seq2", "Pinus sylvestris", 0.8f))

        val job = store.get("job-1")!!
        assertEquals(2, job.results.size)
        assertEquals("seq1", job.results[0].sequenceId)
        assertEquals("seq2", job.results[1].sequenceId)
    }

    @Test
    fun `fail marks job FAILED with error message and persists on next get`() {
        val store = InMemoryJobStore()
        store.create("job-1")

        store.fail("job-1", "kaboom")

        val job = store.get("job-1")!!
        assertEquals(JobStatus.FAILED, job.status)
        assertEquals("kaboom", job.error)
    }

    @Test
    fun `mutating an unknown job throws`() {
        // InMemoryJobStore's private mutate() uses requireNotNull(existing) inside
        // ConcurrentHashMap.compute, which throws IllegalArgumentException (not
        // IllegalStateException) when the job id is unknown.
        val store = InMemoryJobStore()
        assertFailsWith<IllegalArgumentException> {
            store.updateStatus("nope", JobStatus.RUNNING)
        }
    }
}
