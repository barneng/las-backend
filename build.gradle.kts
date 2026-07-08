import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinCompile

plugins {
    kotlin("jvm") version "2.0.0"
}

allprojects {
    group = "com.las.backend"

    apply {
        plugin("kotlin")
    }

    java {
        toolchain {
            languageVersion = JavaLanguageVersion.of(21)
        }
    }

    tasks.withType<JavaCompile> {
        sourceCompatibility = "21"
        targetCompatibility = "21"
    }

    tasks.withType<KotlinCompile> {
        compilerOptions {
            jvmTarget = JvmTarget.JVM_21
        }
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
}