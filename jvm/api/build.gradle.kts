description = "Initial App for L.A.S. Backend Discovery Phase"

val ktorVersion = "2.3.12"

plugins {
    application
    // Version pinned literally (not via the kotlinVersion project property) because the
    // `plugins {}` block is resolved before the rest of the script, so it cannot see
    // properties/variables defined elsewhere in this file. Keep in sync with
    // jvm/gradle.properties' kotlinVersion.
    kotlin("plugin.serialization") version "2.2.21"
}

application {
    mainClass = "com.las.backend.api.MainKt"
}

dependencies {
    // :api no longer runs the analysis pipeline in-process (see :worker); it only needs the
    // messaging contracts (Job/JobStore, AnalysisDispatcher, BlobStore) and NATS wiring.
    implementation(project(":messaging"))

    // NATS Java client: main.kt constructs Connection/JetStream/KeyValue directly, so this module
    // needs its own compile-time dependency (implementation(project(":messaging")) does not leak
    // jnats' types transitively). Keep the version in sync with jvm/messaging/build.gradle.kts.
    implementation("io.nats:jnats:2.21.1")

    // Coroutines for async execution
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")

    // Ktor server: async job-submit + polling HTTP API, CIO engine.
    implementation("io.ktor:ktor-server-core:$ktorVersion")
    implementation("io.ktor:ktor-server-cio:$ktorVersion")
    implementation("io.ktor:ktor-server-content-negotiation:$ktorVersion")
    implementation("io.ktor:ktor-serialization-kotlinx-json:$ktorVersion")
    implementation("io.ktor:ktor-server-call-logging:$ktorVersion")
    implementation("io.ktor:ktor-server-status-pages:$ktorVersion")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")

    // SLF4J API for application logging (dispatcher, routes); logback below provides the backend.
    implementation("org.slf4j:slf4j-api:2.0.13")

    // Logback so Ktor's (SLF4J-based) CallLogging plugin has a backend.
    runtimeOnly("ch.qos.logback:logback-classic:1.5.6")

    // Ktor's in-memory test server: drives Application.module(...) via testApplication {}
    // without binding a real socket/port.
    testImplementation("io.ktor:ktor-server-test-host:$ktorVersion")
}

// useJUnitPlatform() is configured for all modules in the root build.gradle.kts.
