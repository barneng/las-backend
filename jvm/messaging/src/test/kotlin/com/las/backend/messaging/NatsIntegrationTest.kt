package com.las.backend.messaging

import io.nats.client.Connection
import io.nats.client.Nats
import io.nats.client.Options
import io.nats.client.PullSubscribeOptions
import io.nats.client.api.AckPolicy
import io.nats.client.api.ConsumerConfiguration
import kotlinx.serialization.json.Json
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.BeforeEach
import java.time.Duration
import java.util.UUID
import kotlin.test.Test
import kotlin.test.assertEquals

/**
 * Integration tests against a real NATS JetStream server (bootstrap, publish/consume, and
 * NatsKvJobStore round-trip). These auto-SKIP (not fail) when no server is reachable at
 * NATS_URL (default nats://localhost:4222), so `./gradlew build` passes with no server running.
 * Start one locally with `nats-server -js` to actually exercise this class.
 */
class NatsIntegrationTest {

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
        val options = Options.Builder()
            .server(url)
            .connectionTimeout(Duration.ofSeconds(2))
            .maxReconnects(0)
            .build()
        Nats.connect(options)
    } catch (e: Exception) {
        null
    }

    @Test
    fun `ensureInfrastructure creates the stream and KV bucket idempotently`() {
        val nc = connection!!
        NatsBootstrap.ensureInfrastructure(nc)
        // Calling a second time must not throw (idempotent create-if-missing).
        NatsBootstrap.ensureInfrastructure(nc)

        val jsm = nc.jetStreamManagement()
        val streamInfo = jsm.getStreamInfo(NatsTopology.ANALYSIS_STREAM)
        assertEquals(NatsTopology.ANALYSIS_STREAM, streamInfo.configuration.name)

        val kvm = nc.keyValueManagement()
        val kvStatus = kvm.getStatus(NatsTopology.JOB_STATUS_BUCKET)
        assertEquals(NatsTopology.JOB_STATUS_BUCKET, kvStatus.bucketName)
    }

    @Test
    fun `publish via NatsJetStreamDispatcher and consume the AnalysisTask via a durable pull consumer`() {
        val nc = connection!!
        NatsBootstrap.ensureInfrastructure(nc)
        val js = nc.jetStream()
        val jsm = nc.jetStreamManagement()

        // ANALYSIS_JOBS is a WorkQueue-retention stream, which only permits a single filtered
        // consumer per (non-overlapping) filter subject. Since this stream has exactly one
        // subject, at most one filtered consumer may exist on it at a time — including any
        // durable left behind by another test class (e.g. :worker's JobConsumerIntegrationTest,
        // whose durable "analysis-workers" persists on the server after the test process exits,
        // since durable consumers are designed to survive client disconnects). Clear any
        // pre-existing consumers first so this test is self-contained regardless of run order.
        jsm.getConsumerNames(NatsTopology.ANALYSIS_STREAM).forEach { existing ->
            jsm.deleteConsumer(NatsTopology.ANALYSIS_STREAM, existing)
        }

        val durable = "test-consumer-${UUID.randomUUID()}"
        jsm.addOrUpdateConsumer(
            NatsTopology.ANALYSIS_STREAM,
            ConsumerConfiguration.builder()
                .durable(durable)
                .filterSubject(NatsTopology.ANALYSIS_SUBJECT)
                .ackPolicy(AckPolicy.Explicit)
                .build()
        )

        val dispatcher = NatsJetStreamDispatcher(js)
        val task = AnalysisTask(
            jobId = "job-${UUID.randomUUID()}",
            blobKey = "blob.seq",
            format = SequenceFormat.FASTA
        )
        dispatcher.submit(task)

        val subscription = js.subscribe(
            NatsTopology.ANALYSIS_SUBJECT,
            PullSubscribeOptions.builder().stream(NatsTopology.ANALYSIS_STREAM).durable(durable).build()
        )
        try {
            val messages = subscription.fetch(1, Duration.ofSeconds(5))
            assertEquals(1, messages.size)

            val json = Json { ignoreUnknownKeys = true }
            val decoded = json.decodeFromString(
                AnalysisTask.serializer(),
                String(messages[0].data, Charsets.UTF_8)
            )
            assertEquals(task, decoded)
            messages[0].ack()
        } finally {
            subscription.unsubscribe()
            // Delete the durable consumer we created so it doesn't linger on the shared
            // WorkQueue stream and collide with a later run of this (or another) test.
            jsm.deleteConsumer(NatsTopology.ANALYSIS_STREAM, durable)
        }
    }

    @Test
    fun `Job round-trips through NatsKvJobStore backed by a real KV bucket`() {
        val nc = connection!!
        NatsBootstrap.ensureInfrastructure(nc)
        val kv = nc.keyValue(NatsTopology.JOB_STATUS_BUCKET)
        val store = NatsKvJobStore(kv)

        val id = "job-${UUID.randomUUID()}"
        store.create(id)
        store.updateStatus(id, JobStatus.RUNNING)
        store.appendResult(id, SequenceResult("seq1", "Quercus robur", 0.9f))
        store.recordProgress(id, sequencesProcessed = 1, totalSequences = 1)
        val finalJob = store.updateStatus(id, JobStatus.COMPLETED)

        assertEquals(JobStatus.COMPLETED, finalJob.status)
        assertEquals(finalJob, store.get(id))
    }
}
