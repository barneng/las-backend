package com.las.backend.app.inference

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * ONNX Runtime-backed implementation of [SpeciesPredictor]. Loads a model
 * file from the classpath (so it can be packaged alongside the application,
 * e.g. inside a fat/shadow jar) and executes species classification via the
 * ONNX Runtime Java API's native C++ bindings.
 */
class OnnxSpeciesPredictor(
    resourcePath: String,
    private val classLabels: List<String> = DEFAULT_LABELS
) : SpeciesPredictor {

    // OrtEnvironment is thread-safe and manages memory across worker threads
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    // OrtSession executes the graph
    private val session: OrtSession

    init {
        val options = OrtSession.SessionOptions().apply {
            // Optional: Enable CUDA / GPU acceleration if running on GPU nodes
            // addCUDA(0)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        // Load the model bytes from the classpath rather than a filesystem path so the
        // model is packaged alongside the application (e.g. inside a fat/shadow jar).
        val modelBytes = OnnxSpeciesPredictor::class.java.classLoader.getResourceAsStream(resourcePath)
            ?.use { it.readBytes() }
            ?: throw IllegalStateException("ONNX model resource not found on classpath: $resourcePath")

        session = env.createSession(modelBytes, options)
    }

    /**
     * Executes species prediction for a single sequence feature vector.
     */
    override fun predict(features: FloatArray): SpeciesPrediction {
        // 1. Define shape [batch_size = 1, feature_dim = vector.size]
        val shape = longArrayOf(1, features.size.toLong())

        // 2. Wrap the Kotlin FloatArray into an OnnxTensor
        val floatBuffer = FloatBuffer.wrap(features)
        val inputTensor = OnnxTensor.createTensor(env, floatBuffer, shape)

        // 3. Match the input tensor name expected by the exported model
        val inputName = session.inputNames.iterator().next() // e.g., "input_kmers"
        val inputs = mapOf(inputName to inputTensor)

        // 4. Execute Inference
        @Suppress("UNCHECKED_CAST")
        session.run(inputs).use { results ->
            // skl2onnx (zipmap disabled) emits TWO outputs for a classifier: an
            // int64 label tensor and a float32 [batch, numClasses] probability
            // matrix — typically in that order, so we can't assume index 0 is
            // the probabilities. Select the probability output by name first
            // (when the model exposes one whose name contains "prob"), falling
            // back to the first output whose raw value is actually a 2D float
            // array (Array<FloatArray>).
            val probabilityOutputName = session.outputNames.firstOrNull { name ->
                name.contains("prob", ignoreCase = true)
            }

            val namedProbabilities = probabilityOutputName
                ?.let { name -> results.get(name).orElse(null)?.value as? Array<FloatArray> }

            val outputTensor = namedProbabilities
                ?: results.firstNotNullOfOrNull { entry -> entry.value.value as? Array<FloatArray> }
                ?: throw IllegalStateException(
                    "No float32 probability output found among ONNX outputs: ${session.outputNames}"
                )
            val probabilities = outputTensor[0]

            // Find the predicted class index with highest probability
            val maxIndex = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0

            return SpeciesPrediction(
                speciesName = classLabels[maxIndex],
                confidence = probabilities[maxIndex]
            )
        }
    }

    override fun close() {
        session.close()
        env.close()
    }

    companion object {
        // Species target classes mapping index to taxonomic name
        val DEFAULT_LABELS = listOf(
            "Quercus robur",      // Index 0
            "Pinus sylvestris",   // Index 1
            "Fagus sylvatica",    // Index 2
            "Betula pendula"      // Index 3
        )
    }
}
