plugins {
    kotlin("jvm") version "2.0.0"
}

repositories {
    mavenCentral()
}

dependencies {
    // Official ONNX Runtime Java/Kotlin bindings
    implementation("com.microsoft.onnxruntime:onnxruntime:1.18.0")

    // Coroutines for async execution
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.8.1")
}