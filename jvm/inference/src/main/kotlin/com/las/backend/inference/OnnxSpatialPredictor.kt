package com.las.backend.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * ONNX Runtime-backed implementation of [SpatialPredictor]. Loads a model
 * file from the classpath (so it can be packaged alongside the application,
 * e.g. inside a fat/shadow jar) and executes provenance regression via the
 * ONNX Runtime Java API's native C++ bindings.
 */
class OnnxSpatialPredictor(
    resourcePath: String
) : SpatialPredictor {

    // OrtEnvironment is thread-safe and manages memory across worker threads
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    // OrtSession executes the graph
    private val session: OrtSession

    init {
        val options = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        // Load the model bytes from the classpath rather than a filesystem path so the
        // model is packaged alongside the application (e.g. inside a fat/shadow jar).
        val modelBytes = OnnxSpatialPredictor::class.java.classLoader.getResourceAsStream(resourcePath)
            ?.use { it.readBytes() }
            ?: throw IllegalStateException("ONNX model resource not found on classpath: $resourcePath")

        session = env.createSession(modelBytes, options)
    }

    /**
     * Executes provenance regression for a single sequence feature vector,
     * projecting it to a (latitude, longitude) coordinate.
     */
    override fun predict(features: FloatArray): ProvenancePrediction {
        // 1. Define shape [batch_size = 1, feature_dim = vector.size]
        val shape = longArrayOf(1, features.size.toLong())

        // 2. Wrap the Kotlin FloatArray into an OnnxTensor
        val floatBuffer = FloatBuffer.wrap(features)
        val inputTensor = OnnxTensor.createTensor(env, floatBuffer, shape)

        // 3. Match the input tensor name expected by the exported model
        val inputName = session.inputNames.iterator().next() // e.g., "kmer_vector"
        val inputs = mapOf(inputName to inputTensor)

        // 4. Execute inference. Unlike the species classifier, the trained regressor
        // (RandomForestRegressor, train_spatial.py) exposes a single float32 [1, 2]
        // output (latitude, longitude) — no zipmap/label-tensor ambiguity to resolve.
        session.run(inputs).use { results ->
            @Suppress("UNCHECKED_CAST")
            val coordinateRow = results
                .firstNotNullOfOrNull { entry -> entry.value.value as? Array<FloatArray> }
                ?.firstOrNull()
                ?: throw IllegalStateException(
                    "No float32 [1, 2] coordinate output found among ONNX outputs: ${session.outputNames}"
                )

            check(coordinateRow.size == 2) {
                "Expected a 2-element (latitude, longitude) output, got ${coordinateRow.size} element(s)"
            }

            return ProvenancePrediction(
                coordinate = GeoCoordinate(
                    latitude = coordinateRow[0].toDouble(),
                    longitude = coordinateRow[1].toDouble()
                )
            )
        }
    }

    override fun close() {
        session.close()
        env.close()
    }
}
