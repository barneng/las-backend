package com.las.backend.api

import com.las.backend.messaging.AnalysisDispatcher
import com.las.backend.messaging.BlobStore
import com.las.backend.messaging.JobStore
import com.las.backend.messaging.LocalFsBlobStore
import com.las.backend.messaging.NatsBootstrap
import com.las.backend.messaging.NatsConfig
import com.las.backend.messaging.NatsJetStreamDispatcher
import com.las.backend.messaging.NatsKvJobStore
import com.las.backend.messaging.NatsTopology
import org.slf4j.LoggerFactory
import io.ktor.http.HttpStatusCode
import io.ktor.serialization.kotlinx.json.json
import io.ktor.server.application.Application
import io.ktor.server.application.ApplicationStopping
import io.ktor.server.application.install
import io.ktor.server.cio.CIO
import io.ktor.server.engine.embeddedServer
import io.ktor.server.plugins.callloging.CallLogging
import io.ktor.server.plugins.contentnegotiation.ContentNegotiation
import io.ktor.server.plugins.statuspages.StatusPages
import io.ktor.server.response.respond
import io.ktor.server.routing.routing
import io.nats.client.Connection
import kotlinx.serialization.json.Json
import org.slf4j.event.Level

private val logger = LoggerFactory.getLogger("com.las.backend.api.Main")

/**
 * Ktor application module: wires the Job/Analysis abstractions into the HTTP layer. Kept
 * separate from [main] so it can also be driven directly by tests (e.g. via
 * `testApplication { application { module(...) } }`) without starting a real server.
 */
fun Application.module(
    jobStore: JobStore,
    blobStore: BlobStore,
    dispatcher: AnalysisDispatcher,
    natsHealthy: () -> Boolean
) {
    install(ContentNegotiation) {
        json(Json { ignoreUnknownKeys = true; encodeDefaults = true })
    }

    install(CallLogging) {
        level = Level.INFO
    }

    install(StatusPages) {
        exception<Throwable> { call, cause ->
            logger.error("Unhandled exception processing ${call.request.local.uri}", cause)
            call.respond(
                HttpStatusCode.InternalServerError,
                ErrorResponse(cause.message ?: "Internal server error")
            )
        }
    }

    routing {
        healthRoute(natsHealthy)
        jobRoutes(jobStore, blobStore, dispatcher)
    }
}

fun main() {
    val port = System.getenv("PORT")?.toIntOrNull() ?: 8080

    val nc = NatsBootstrap.connect(NatsConfig())
    NatsBootstrap.ensureInfrastructure(nc)

    val js = nc.jetStream()
    val kv = nc.keyValue(NatsTopology.JOB_STATUS_BUCKET)

    val jobStore: JobStore = NatsKvJobStore(kv)
    val blobStore: BlobStore = LocalFsBlobStore()
    val dispatcher: AnalysisDispatcher = NatsJetStreamDispatcher(js)

    val server = embeddedServer(CIO, port = port) {
        module(jobStore, blobStore, dispatcher) { nc.status == Connection.Status.CONNECTED }

        environment.monitor.subscribe(ApplicationStopping) {
            logger.info("Application stopping: closing NATS connection")
            nc.close()
        }
    }

    logger.info("Starting L.A.S. API on port $port (NATS ${nc.connectedUrl})")
    server.start(wait = true)
}
