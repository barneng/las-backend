package com.las.backend.app.service

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

data class SpeciesPrediction(
    val speciesName: String,
    val confidence: Float
)

class TreeModelInference(modelPath: String) : AutoCloseable {

    // OrtEnvironment is thread-safe and manages memory across worker threads
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()

    // OrtSession executes the graph
    private val session: OrtSession

    // Species target classes mapping index to taxonomic name
    private val classLabels = listOf(
        "Quercus robur",      // Index 0
        "Pinus sylvestris",   // Index 1
        "Fagus sylvatica",    // Index 2
        "Betula pendula"      // Index 3
    )

    init {
        val options = OrtSession.SessionOptions().apply {
            // Optional: Enable CUDA / GPU acceleration if running on GPU nodes
            // addCUDA(0) 
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelPath, options)
    }

    /**
     * Executes species prediction for a single sequence k-mer feature vector.
     */
    fun predictSpecies(kmerVector: FloatArray): SpeciesPrediction {
        // 1. Define shape [batch_size = 1, feature_dim = vector.size]
        val shape = longArrayOf(1, kmerVector.size.toLong())

        // 2. Wrap the Kotlin FloatArray into an OnnxTensor
        val floatBuffer = FloatBuffer.wrap(kmerVector)
        val inputTensor = OnnxTensor.createTensor(env, floatBuffer, shape)

        // 3. Match the input tensor name expected by the exported model
        val inputName = session.inputNames.iterator().next() // e.g., "input_kmers"
        val inputs = mapOf(inputName to inputTensor)

        // 4. Execute Inference
        session.run(inputs).use { results ->
            // Extract the first output tensor (e.g., probability distribution)
            val outputTensor = results.get(0).value as Array<FloatArray>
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
}