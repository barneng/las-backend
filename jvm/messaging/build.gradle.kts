description = "NATS JetStream messaging: job-state contracts, work-queue dispatch, and blob storage."

plugins {
    // Version pinned literally (not via the kotlinVersion project property) because the
    // `plugins {}` block is resolved before the rest of the script, so it cannot see
    // properties/variables defined elsewhere in this file. Keep in sync with
    // jvm/gradle.properties' kotlinVersion.
    kotlin("plugin.serialization") version "2.2.21"
}

dependencies {
    // NATS Java client: JetStream (work-queue streams) + Key-Value (job status cache).
    // Deliberately the only messaging-technology dependency in this module; :messaging must
    // not depend on :pipeline or :inference so :api can use it without pulling in ONNX Runtime.
    implementation("io.nats:jnats:2.21.1")

    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")

    // SLF4J API for logging inside NatsBootstrap/NatsJetStreamDispatcher; consumers of this
    // module (api, worker) provide the logging backend (logback).
    implementation("org.slf4j:slf4j-api:2.0.13")
}

// useJUnitPlatform() is configured for all modules in the root build.gradle.kts.
