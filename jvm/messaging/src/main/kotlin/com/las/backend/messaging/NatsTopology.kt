package com.las.backend.messaging

/**
 * Shared naming constants for every NATS JetStream/KV resource this system touches. Kept in one
 * place so :api, :worker, and any future KEDA `ScaledObject` (which needs the stream + consumer
 * name to read consumer pending count) all agree on the same topology.
 */
object NatsTopology {
    /** JetStream stream backing the work queue of submitted analysis jobs. */
    const val ANALYSIS_STREAM = "ANALYSIS_JOBS"

    /** Subject analysis tasks are published to / consumed from within [ANALYSIS_STREAM]. */
    const val ANALYSIS_SUBJECT = "analysis.job.submit"

    /** Key-Value bucket holding the current [Job] state, keyed by job id. */
    const val JOB_STATUS_BUCKET = "JOB_STATUS"

    /**
     * Durable JetStream pull-consumer name used by every :worker replica. Sharing one durable
     * name across replicas is what makes them cooperate as a pull-based competing-consumer pool,
     * and it's the name KEDA's NATS JetStream scaler polls for consumer pending/lag.
     */
    const val WORKER_DURABLE_CONSUMER = "analysis-workers"
}
