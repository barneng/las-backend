package com.las.backend.worker

import com.las.backend.inference.OnnxSpatialPredictor
import com.las.backend.inference.OnnxSpeciesPredictor
import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.InMemoryJobStore
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.LocalFsBlobStore
import com.las.backend.messaging.NatsBootstrap
import com.las.backend.messaging.NatsJetStreamDispatcher
import com.las.backend.messaging.NatsTopology
import com.las.backend.messaging.SequenceFormat
import io.nats.client.Connection
import io.nats.client.Nats
import io.nats.client.Options
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.BeforeEach
import org.junit.jupiter.api.io.TempDir
import java.io.ByteArrayInputStream
import java.nio.file.Path
import java.time.Duration
import java.util.UUID
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull

/**
 * End-to-end integration test driving the real [JobConsumer] (durable JetStream pull consumer)
 * against a live NATS JetStream server: publishes an [AnalysisTask] via [NatsJetStreamDispatcher]
 * and asserts the consumer picks it up and runs it through a real [AnalysisRunner] to completion.
 *
 * Auto-SKIPs (not fails) when no server is reachable at NATS_URL (default nats://localhost:4222),
 * so `./gradlew build` passes with no server running. Start one locally with `nats-server -js`.
 */
class JobConsumerIntegrationTest {

    private val natsUrl = System.getenv("NATS_URL") ?: "nats://localhost:4222"
    private var connection: Connection? = null

    @BeforeEach
    fun connectOrSkip() {
        val nc = tryConnect(natsUrl)
        assumeTrue(nc != null, "NATS not reachable at $natsUrl; skipping integration test")
        connection = nc
    }

    @AfterEach
    fun disconnect() {
        connection?.close()
    }

    private fun tryConnect(url: String): Connection? = try {
        Nats.connect(
            Options.Builder()
                .server(url)
                .connectionTimeout(Duration.ofSeconds(2))
                .maxReconnects(0)
                .build()
        )
    } catch (e: Exception) {
        null
    }

    @Test
    fun `JobConsumer consumes a published AnalysisTask and drives it to COMPLETED`(@TempDir tempDir: Path) = runBlocking {
        val nc = connection!!
        NatsBootstrap.ensureInfrastructure(nc)

        val js = nc.jetStream()
        val jsm = nc.jetStreamManagement()

        // ANALYSIS_JOBS is a WorkQueue-retention stream: only one filtered consumer may exist
        // per (non-overlapping) filter subject. Clear any pre-existing consumer left behind by a
        // previous run of this test, or by :messaging's NatsIntegrationTest, so JobConsumer's
        // ensureConsumer() (which always uses the fixed durable name
        // NatsTopology.WORKER_DURABLE_CONSUMER) doesn't collide with a differently-named one.
        jsm.getConsumerNames(NatsTopology.ANALYSIS_STREAM).forEach { existing ->
            jsm.deleteConsumer(NatsTopology.ANALYSIS_STREAM, existing)
        }

        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)

        OnnxSpeciesPredictor("models/tree_species_model.onnx").use { predictor ->
        OnnxSpatialPredictor("models/tree_provenance_model.onnx").use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)
            val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
            val consumer = JobConsumer(js, jsm, runner, scope)
            consumer.start()

            try {
                val jobId = "job-${UUID.randomUUID()}"
                val blobKey = "$jobId.seq"
                jobStore.create(jobId)
                blobStore.put(blobKey, ByteArrayInputStream(">seq1\nACGTACGTACGT".toByteArray()))

                NatsJetStreamDispatcher(js).submit(
                    AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTA)
                )

                val deadline = System.currentTimeMillis() + 20_000
                var job = jobStore.get(jobId)
                while (System.currentTimeMillis() < deadline &&
                    (job == null || job.status == JobStatus.PENDING || job.status == JobStatus.RUNNING)
                ) {
                    delay(200)
                    job = jobStore.get(jobId)
                }

                assertNotNull(job)
                assertEquals(JobStatus.COMPLETED, job.status)
                assertEquals(1, job.results.size)
                assertEquals("seq1", job.results.single().sequenceId)
            } finally {
                consumer.stop()
                // Clean up the durable consumer so it doesn't linger on the shared WorkQueue
                // stream and collide with a later test run.
                jsm.deleteConsumer(NatsTopology.ANALYSIS_STREAM, NatsTopology.WORKER_DURABLE_CONSUMER)
            }
        }
        }
    }
}
