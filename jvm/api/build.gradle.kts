description = "Initial App for L.A.S. Backend Discovery Phase"

plugins {
    application
}

application {
    mainClass = "com.las.backend.api.MainKt"
}

dependencies {
    implementation(project(":pipeline"))
    implementation(project(":inference"))

    // Coroutines for async execution
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")
}

tasks.test {
    useJUnitPlatform()
}
