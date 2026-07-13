package com.las.backend.messaging

import io.nats.client.JetStream
import kotlinx.serialization.json.Json

/**
 * [AnalysisDispatcher] that publishes each [AnalysisTask] as a JSON message onto
 * [NatsTopology.ANALYSIS_SUBJECT] within [NatsTopology.ANALYSIS_STREAM]. `JetStream.publish` waits
 * for the broker's durable-write acknowledgement, so a successful [submit] call guarantees the
 * task has been durably persisted to the stream before the HTTP layer returns 202.
 */
class NatsJetStreamDispatcher(private val js: JetStream) : AnalysisDispatcher {

    private val json = Json { encodeDefaults = true }

    override fun submit(task: AnalysisTask) {
        val bytes = json.encodeToString(AnalysisTask.serializer(), task).toByteArray(Charsets.UTF_8)
        js.publish(NatsTopology.ANALYSIS_SUBJECT, bytes)
    }
}
