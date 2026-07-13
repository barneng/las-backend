package com.las.backend.messaging

import kotlinx.serialization.json.Json
import kotlin.test.Test
import kotlin.test.assertEquals

class JsonRoundTripTest {

    private val json = Json { encodeDefaults = true }

    @Test
    fun `AnalysisTask round-trips through JSON including enum format`() {
        val task = AnalysisTask(jobId = "job-1", blobKey = "job-1.seq", format = SequenceFormat.FASTQ)

        val encoded = json.encodeToString(AnalysisTask.serializer(), task)
        val decoded = json.decodeFromString(AnalysisTask.serializer(), encoded)

        assertEquals(task, decoded)
        assertEquals(SequenceFormat.FASTQ, decoded.format)
    }

    @Test
    fun `Job round-trips through JSON with default fields`() {
        val job = Job(id = "job-1")

        val encoded = json.encodeToString(Job.serializer(), job)
        val decoded = json.decodeFromString(Job.serializer(), encoded)

        assertEquals(job, decoded)
        assertEquals(JobStatus.PENDING, decoded.status)
        assertEquals(emptyList(), decoded.results)
    }

    @Test
    fun `Job round-trips through JSON with all fields populated, incl status enum and result list`() {
        val job = Job(
            id = "job-2",
            status = JobStatus.COMPLETED,
            sequencesProcessed = 2,
            totalSequences = 2,
            results = listOf(
                SequenceResult(sequenceId = "seq1", speciesName = "Quercus robur", confidence = 0.91f),
                SequenceResult(sequenceId = "seq2", speciesName = "Pinus sylvestris", confidence = 0.77f)
            ),
            error = null
        )

        val encoded = json.encodeToString(Job.serializer(), job)
        val decoded = json.decodeFromString(Job.serializer(), encoded)

        assertEquals(job, decoded)
        assertEquals(JobStatus.COMPLETED, decoded.status)
        assertEquals(2, decoded.results.size)
        assertEquals("Quercus robur", decoded.results[0].speciesName)
    }

    @Test
    fun `Job round-trips through JSON in FAILED state with error message`() {
        val job = Job(id = "job-3", status = JobStatus.FAILED, error = "boom")

        val encoded = json.encodeToString(Job.serializer(), job)
        val decoded = json.decodeFromString(Job.serializer(), encoded)

        assertEquals(job, decoded)
        assertEquals("boom", decoded.error)
    }
}
