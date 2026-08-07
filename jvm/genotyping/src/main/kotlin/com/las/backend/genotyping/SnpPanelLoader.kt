package com.las.backend.genotyping

import kotlinx.serialization.json.Json
import java.io.InputStream

/**
 * Loads an [SnpPanel] from JSON — either an arbitrary [InputStream] (for
 * tests, or any future storage backend) or a classpath resource (production:
 * shipped alongside the trained `.onnx` model, the same way
 * `model_manifest.json` already is for the k-mer models).
 */
object SnpPanelLoader {
    private val json = Json { ignoreUnknownKeys = true }

    fun load(input: InputStream): SnpPanel = json.decodeFromString(SnpPanel.serializer(), input.readBytes().decodeToString())

    fun loadFromClasspath(resourcePath: String): SnpPanel {
        val stream = SnpPanelLoader::class.java.classLoader.getResourceAsStream(resourcePath)
            ?: throw IllegalStateException("SNP panel resource not found on classpath: $resourcePath")
        return stream.use { load(it) }
    }
}

/**
 * Loads per-locus training-set mean dosage (locus id -> mean dosage),
 * shipped as a second resource alongside the panel and model. Used by
 * [GenotypeVectorizer] to impute no-calls the same way training-time
 * imputation did (mirrors `python/training/forgenius_source.py`'s
 * `_mean_impute`).
 */
object LocusStatsLoader {
    private val json = Json { ignoreUnknownKeys = true }

    fun load(input: InputStream): Map<String, Float> =
        json.decodeFromString(input.readBytes().decodeToString())

    fun loadFromClasspath(resourcePath: String): Map<String, Float> {
        val stream = LocusStatsLoader::class.java.classLoader.getResourceAsStream(resourcePath)
            ?: throw IllegalStateException("Locus stats resource not found on classpath: $resourcePath")
        return stream.use { load(it) }
    }
}
