package com.las.backend.messaging

/**
 * Decoupling contract for handing an [AnalysisTask] off for processing. [submit] must return
 * (relatively) quickly; it does not run the analysis pipeline inline. [NatsJetStreamDispatcher]
 * publishes the task onto [NatsTopology.ANALYSIS_STREAM], where a durable pull-consumer running
 * inside a :worker K8s pod picks it up and performs the actual work.
 */
interface AnalysisDispatcher {
    fun submit(task: AnalysisTask)
}
