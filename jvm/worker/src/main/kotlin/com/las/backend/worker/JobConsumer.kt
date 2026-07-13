package com.las.backend.worker

import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.NatsTopology
import io.nats.client.JetStream
import io.nats.client.JetStreamManagement
import io.nats.client.JetStreamSubscription
import io.nats.client.PullSubscribeOptions
import io.nats.client.api.AckPolicy
import io.nats.client.api.ConsumerConfiguration
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.slf4j.LoggerFactory
import java.time.Duration

/**
 * A durable JetStream PULL consumer (durable name [NatsTopology.WORKER_DURABLE_CONSUMER],
 * `AckPolicy.Explicit`, filtered to [NatsTopology.ANALYSIS_SUBJECT]) driven by a non-blocking
 * coroutine loop. Every :worker replica shares the same durable name, so JetStream fans work out
 * across replicas as a competing-consumer pool — this is exactly the "consumer pending" signal
 * KEDA's NATS JetStream scaler polls to scale the worker Deployment from 0 to N.
 *
 * Fetch/ack calls into the NATS client are blocking I/O, so the loop body runs on
 * [Dispatchers.IO]; [AnalysisRunner.run] itself cooperatively yields between sequences.
 */
class JobConsumer(
    private val js: JetStream,
    private val jsm: JetStreamManagement,
    private val runner: AnalysisRunner,
    private val scope: CoroutineScope
) {
    private val logger = LoggerFactory.getLogger(JobConsumer::class.java)
    private val json = kotlinx.serialization.json.Json { ignoreUnknownKeys = true }

    private var loopJob: Job? = null
    private lateinit var subscription: JetStreamSubscription

    fun start() {
        ensureConsumer()
        subscription = js.subscribe(
            NatsTopology.ANALYSIS_SUBJECT,
            PullSubscribeOptions.builder()
                .stream(NatsTopology.ANALYSIS_STREAM)
                .durable(NatsTopology.WORKER_DURABLE_CONSUMER)
                .build()
        )

        loopJob = scope.launch(Dispatchers.IO) {
            logger.info(
                "JobConsumer started: stream=${NatsTopology.ANALYSIS_STREAM} " +
                    "subject=${NatsTopology.ANALYSIS_SUBJECT} durable=${NatsTopology.WORKER_DURABLE_CONSUMER}"
            )
            while (isActive) {
                val messages = try {
                    subscription.fetch(10, Duration.ofSeconds(5))
                } catch (e: Exception) {
                    logger.warn("JetStream fetch failed, retrying", e)
                    emptyList()
                }

                for (message in messages) {
                    try {
                        val task = json.decodeFromString(AnalysisTask.serializer(), String(message.data, Charsets.UTF_8))
                        logger.info("Processing job ${task.jobId} (blob=${task.blobKey}, format=${task.format})")
                        runner.run(task)
                        message.ack()
                    } catch (e: Exception) {
                        // Judgment call: ack even when processing throws, rather than nak/let it
                        // redeliver. AnalysisRunner already catches pipeline failures internally
                        // and marks the job FAILED in the store, so this branch only fires for
                        // failures *outside* that (e.g. a malformed/undeserializable message). In
                        // both cases, acking avoids a poison message being redelivered forever and
                        // starving the queue. A production system would instead redeliver a
                        // bounded number of times (via `maxDeliver` on the consumer config) and
                        // route exhausted messages to a dead-letter subject for inspection, rather
                        // than a blanket immediate ack.
                        logger.error("Failed to process message; acking to avoid redelivery storm", e)
                        try {
                            message.ack()
                        } catch (ackError: Exception) {
                            logger.error("Failed to ack message after processing failure", ackError)
                        }
                    }
                }
            }
        }
    }

    private fun ensureConsumer() {
        val config = ConsumerConfiguration.builder()
            .durable(NatsTopology.WORKER_DURABLE_CONSUMER)
            .filterSubject(NatsTopology.ANALYSIS_SUBJECT)
            .ackPolicy(AckPolicy.Explicit)
            .build()
        jsm.addOrUpdateConsumer(NatsTopology.ANALYSIS_STREAM, config)
    }

    /** Cancels the poll loop and waits for any in-flight message to finish processing. */
    suspend fun stop() {
        loopJob?.cancelAndJoin()
        if (::subscription.isInitialized) {
            subscription.unsubscribe()
        }
    }
}
