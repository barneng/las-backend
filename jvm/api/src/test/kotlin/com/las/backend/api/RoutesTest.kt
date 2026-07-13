package com.las.backend.api

import com.las.backend.messaging.AnalysisDispatcher
import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.InMemoryJobStore
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.LocalFsBlobStore
import com.las.backend.messaging.SequenceFormat
import io.ktor.client.request.get
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.HttpStatusCode
import io.ktor.server.testing.testApplication
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

/** [AnalysisDispatcher] test double that just records every submitted task in memory. */
private class RecordingDispatcher : AnalysisDispatcher {
    val submitted = CopyOnWriteArrayList<AnalysisTask>()
    override fun submit(task: AnalysisTask) {
        submitted.add(task)
    }
}

class RoutesTest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun body(text: String): kotlinx.serialization.json.JsonObject =
        json.parseToJsonElement(text).jsonObject

    @Test
    fun `GET health returns 200 when NATS is healthy`(@TempDir tempDir: Path) = testApplication {
        application {
            module(InMemoryJobStore(), LocalFsBlobStore(tempDir), RecordingDispatcher()) { true }
        }

        val response = client.get("/health")
        assertEquals(HttpStatusCode.OK, response.status)
        val json = body(response.bodyAsText())
        assertEquals("ok", json["status"]?.jsonPrimitive?.content)
    }

    @Test
    fun `GET health returns 503 when NATS is unhealthy`(@TempDir tempDir: Path) = testApplication {
        application {
            module(InMemoryJobStore(), LocalFsBlobStore(tempDir), RecordingDispatcher()) { false }
        }

        val response = client.get("/health")
        assertEquals(HttpStatusCode.ServiceUnavailable, response.status)
    }

    @Test
    fun `POST jobs with format=fasta creates a PENDING job, dispatches a task, and stores the blob`(@TempDir tempDir: Path) =
        testApplication {
            val jobStore = InMemoryJobStore()
            val blobStore = LocalFsBlobStore(tempDir)
            val dispatcher = RecordingDispatcher()
            application {
                module(jobStore, blobStore, dispatcher) { true }
            }

            val response = client.post("/api/v1/jobs?format=fasta") {
                setBody(">seq1\nACGTACGT")
            }

            assertEquals(HttpStatusCode.Accepted, response.status)
            val payload = body(response.bodyAsText())
            val jobId = payload["jobId"]?.jsonPrimitive?.content
            assertNotNull(jobId)
            assertEquals("PENDING", payload["status"]?.jsonPrimitive?.content)
            assertEquals("/api/v1/jobs/$jobId", payload["pollUrl"]?.jsonPrimitive?.content)

            val job = jobStore.get(jobId)
            assertNotNull(job)
            assertEquals(JobStatus.PENDING, job.status)

            assertEquals(1, dispatcher.submitted.size)
            val task = dispatcher.submitted.single()
            assertEquals(jobId, task.jobId)
            assertEquals(SequenceFormat.FASTA, task.format)

            val storedBytes = blobStore.openStream(task.blobKey).use { it.readBytes() }
            assertEquals(">seq1\nACGTACGT", String(storedBytes, Charsets.UTF_8))
        }

    @Test
    fun `POST jobs with format=fastq is honored explicitly`(@TempDir tempDir: Path) = testApplication {
        val jobStore = InMemoryJobStore()
        val dispatcher = RecordingDispatcher()
        application {
            module(jobStore, LocalFsBlobStore(tempDir), dispatcher) { true }
        }

        val response = client.post("/api/v1/jobs?format=fastq") {
            setBody("@seq1\nACGT\n+\nIIII")
        }

        assertEquals(HttpStatusCode.Accepted, response.status)
        assertEquals(SequenceFormat.FASTQ, dispatcher.submitted.single().format)
    }

    @Test
    fun `POST jobs sniffs FASTA format from a leading gt when format is not specified`(@TempDir tempDir: Path) =
        testApplication {
            val dispatcher = RecordingDispatcher()
            application {
                module(InMemoryJobStore(), LocalFsBlobStore(tempDir), dispatcher) { true }
            }

            val response = client.post("/api/v1/jobs") {
                setBody(">seq1\nACGT")
            }

            assertEquals(HttpStatusCode.Accepted, response.status)
            assertEquals(SequenceFormat.FASTA, dispatcher.submitted.single().format)
        }

    @Test
    fun `POST jobs sniffs FASTQ format from a leading at when format is not specified`(@TempDir tempDir: Path) =
        testApplication {
            val dispatcher = RecordingDispatcher()
            application {
                module(InMemoryJobStore(), LocalFsBlobStore(tempDir), dispatcher) { true }
            }

            val response = client.post("/api/v1/jobs") {
                setBody("@seq1\nACGT\n+\nIIII")
            }

            assertEquals(HttpStatusCode.Accepted, response.status)
            assertEquals(SequenceFormat.FASTQ, dispatcher.submitted.single().format)
        }

    @Test
    fun `POST jobs with unsniffable body and no format param returns 400`(@TempDir tempDir: Path) = testApplication {
        val dispatcher = RecordingDispatcher()
        application {
            module(InMemoryJobStore(), LocalFsBlobStore(tempDir), dispatcher) { true }
        }

        val response = client.post("/api/v1/jobs") {
            setBody("this is not fasta or fastq")
        }

        assertEquals(HttpStatusCode.BadRequest, response.status)
        assertTrue(dispatcher.submitted.isEmpty())
    }

    @Test
    fun `GET jobs by id returns the job`(@TempDir tempDir: Path) = testApplication {
        val jobStore = InMemoryJobStore()
        jobStore.create("existing-job")
        application {
            module(jobStore, LocalFsBlobStore(tempDir), RecordingDispatcher()) { true }
        }

        val response = client.get("/api/v1/jobs/existing-job")
        assertEquals(HttpStatusCode.OK, response.status)
        val payload = body(response.bodyAsText())
        assertEquals("existing-job", payload["id"]?.jsonPrimitive?.content)
        assertEquals("PENDING", payload["status"]?.jsonPrimitive?.content)
    }

    @Test
    fun `GET jobs by unknown id returns 404`(@TempDir tempDir: Path) = testApplication {
        application {
            module(InMemoryJobStore(), LocalFsBlobStore(tempDir), RecordingDispatcher()) { true }
        }

        val response = client.get("/api/v1/jobs/does-not-exist")
        assertEquals(HttpStatusCode.NotFound, response.status)
    }
}
