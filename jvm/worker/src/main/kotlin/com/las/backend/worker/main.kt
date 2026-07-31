package com.las.backend.worker

import com.las.backend.inference.OnnxSpatialPredictor
import com.las.backend.inference.OnnxSpeciesPredictor
import com.las.backend.messaging.LocalFsBlobStore
import com.las.backend.messaging.NatsBootstrap
import com.las.backend.messaging.NatsConfig
import com.las.backend.messaging.NatsKvJobStore
import com.las.backend.messaging.NatsTopology
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.runBlocking
import org.slf4j.LoggerFactory
import java.util.concurrent.CountDownLatch

private val logger = LoggerFactory.getLogger("com.las.backend.worker.Main")

fun main() {
    val nc = NatsBootstrap.connect(NatsConfig())
    NatsBootstrap.ensureInfrastructure(nc)

    val js = nc.jetStream()
    val jsm = nc.jetStreamManagement()
    val kv = nc.keyValue(NatsTopology.JOB_STATUS_BUCKET)

    val speciesPredictor = OnnxSpeciesPredictor("models/tree_species_model.onnx")
    val spatialPredictor = OnnxSpatialPredictor("models/tree_provenance_model.onnx")
    val jobStore = NatsKvJobStore(kv)
    val blobStore = LocalFsBlobStore()
    val runner = AnalysisRunner(jobStore, blobStore, speciesPredictor, spatialPredictor)

    // Application-scoped coroutine scope for the consumer loop. SupervisorJob so a failure
    // processing one message doesn't tear down the loop itself (AnalysisRunner/JobConsumer
    // already contain failures at the message level).
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    val consumer = JobConsumer(js, jsm, runner, scope)
    consumer.start()

    val shutdownLatch = CountDownLatch(1)
    Runtime.getRuntime().addShutdownHook(
        Thread {
            logger.info("Shutdown signal received: draining in-flight work before exit")
            try {
                runBlocking { consumer.stop() }
            } catch (e: Exception) {
                logger.warn("Error while stopping JobConsumer", e)
            }
            speciesPredictor.close()
            spatialPredictor.close()
            nc.close()
            shutdownLatch.countDown()
        }
    )

    logger.info("L.A.S. worker started; connected to NATS at ${nc.connectedUrl}")
    shutdownLatch.await()
}
