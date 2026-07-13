package com.las.backend.messaging

import io.nats.client.Connection
import io.nats.client.Nats
import io.nats.client.Options
import io.nats.client.api.KeyValueConfiguration
import io.nats.client.api.RetentionPolicy
import io.nats.client.api.StorageType
import io.nats.client.api.StreamConfiguration
import org.slf4j.LoggerFactory
import java.time.Duration

/** NATS connection configuration. [url] defaults to env `NATS_URL`, then `nats://localhost:4222`. */
data class NatsConfig(
    val url: String = System.getenv("NATS_URL") ?: "nats://localhost:4222"
)

/**
 * Connects to NATS and idempotently ensures the JetStream/KV infrastructure this system relies on
 * exists, so :api and :worker can both call this on startup regardless of which one happens to
 * run first against a fresh NATS server.
 */
object NatsBootstrap {

    private val logger = LoggerFactory.getLogger(NatsBootstrap::class.java)

    /** Opens a blocking connection to NATS, retrying the initial handshake per [Options] defaults. */
    fun connect(config: NatsConfig = NatsConfig()): Connection {
        val options = Options.Builder()
            .server(config.url)
            .connectionTimeout(Duration.ofSeconds(5))
            .maxReconnects(-1)
            .build()
        logger.info("Connecting to NATS at ${config.url}")
        return Nats.connect(options)
    }

    /**
     * Ensures [NatsTopology.ANALYSIS_STREAM] (WorkQueue retention, so JetStream drops messages
     * once acked and consumer-pending is a meaningful KEDA scaling signal) and
     * [NatsTopology.JOB_STATUS_BUCKET] both exist. Safe to call from every process on every
     * startup: creation is attempted only if a lookup first fails, and a failed creation because
     * another process won the race is treated as success (re-verified with another lookup).
     */
    fun ensureInfrastructure(nc: Connection) {
        ensureStream(nc)
        ensureKvBucket(nc)
    }

    private fun ensureStream(nc: Connection) {
        val jsm = nc.jetStreamManagement()
        val config = StreamConfiguration.builder()
            .name(NatsTopology.ANALYSIS_STREAM)
            .subjects(NatsTopology.ANALYSIS_SUBJECT)
            .retentionPolicy(RetentionPolicy.WorkQueue)
            .storageType(StorageType.File)
            .build()

        ensureExists(
            resource = "stream ${NatsTopology.ANALYSIS_STREAM}",
            check = { jsm.getStreamInfo(NatsTopology.ANALYSIS_STREAM) },
            create = { jsm.addStream(config) }
        )
    }

    private fun ensureKvBucket(nc: Connection) {
        val kvm = nc.keyValueManagement()
        val config = KeyValueConfiguration.builder()
            .name(NatsTopology.JOB_STATUS_BUCKET)
            .storageType(StorageType.File)
            .build()

        ensureExists(
            resource = "KV bucket ${NatsTopology.JOB_STATUS_BUCKET}",
            check = { kvm.getStatus(NatsTopology.JOB_STATUS_BUCKET) },
            create = { kvm.create(config) }
        )
    }

    /**
     * Runs [check]; if it throws, attempts [create]; if [create] *also* throws (e.g. a
     * concurrent process created the resource between our check and create), re-runs [check] to
     * confirm the resource now exists rather than assuming failure.
     */
    private fun ensureExists(resource: String, check: () -> Unit, create: () -> Unit) {
        try {
            check()
            logger.debug("$resource already exists")
        } catch (firstError: Exception) {
            try {
                create()
                logger.info("Created $resource")
            } catch (createError: Exception) {
                try {
                    check()
                    logger.debug("$resource was created concurrently by another process")
                } catch (secondError: Exception) {
                    throw IllegalStateException("Failed to ensure $resource exists", createError)
                }
            }
        }
    }
}
