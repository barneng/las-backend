import org.gradle.kotlin.dsl.kotlin

rootProject.name = "las-backend"
include(
    "pipeline",
    "inference",
    "api",
)

pluginManagement {
    val kotlinVersion: String by settings
    plugins {
        kotlin("jvm") version kotlinVersion
    }

    repositories {
        mavenLocal()
        gradlePluginPortal()
    }
}