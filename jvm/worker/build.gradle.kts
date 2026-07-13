description = "K8s worker: consumes AnalysisTasks from NATS JetStream and runs the DNA analysis pipeline."

plugins {
    application
}

application {
    mainClass = "com.las.backend.worker.MainKt"
}

dependencies {
    implementation(project(":messaging"))
    implementation(project(":pipeline"))
    implementation(project(":inference"))

    // NATS Java client: main.kt/JobConsumer construct Connection/JetStream/KeyValue directly, so
    // this module needs its own compile-time dependency (implementation(project(":messaging"))
    // does not leak jnats' types transitively). Keep the version in sync with
    // jvm/messaging/build.gradle.kts.
    implementation("io.nats:jnats:2.21.1")

    // JobConsumer decodes the AnalysisTask JSON payload directly off each NATS message.
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")

    // Coroutines for the non-blocking JetStream pull-consumer loop.
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")

    // SLF4J API for application logging; logback below provides the backend.
    implementation("org.slf4j:slf4j-api:2.0.13")
    runtimeOnly("ch.qos.logback:logback-classic:1.5.6")
}

// useJUnitPlatform() is configured for all modules in the root build.gradle.kts.
