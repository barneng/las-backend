package com.las.backend.app

import com.las.backend.app.inference.OnnxSpeciesPredictor
import com.las.backend.app.pipeline.DnaSequence
import com.las.backend.app.pipeline.KmerFeatureExtractor
import com.las.backend.app.pipeline.SequenceQc
import kotlinx.coroutines.runBlocking

fun main() = runBlocking {
    val sampleDna = "ATCGGCTAAGCTAGCAGGCTAGCTAGGCTAGCTAGCTGATCGATCGATC"

    println("Processing Sequence... Length: ${sampleDna.length} bases")

    // 1. Build the raw sequence record and run it through QC/normalization.
    val rawSequence = DnaSequence(id = "sample-1", bases = sampleDna)
    val normalizedSequence = SequenceQc.normalize(rawSequence)

    // 2. Vectorize the normalized sequence via the modular feature extractor.
    val featureExtractor = KmerFeatureExtractor(k = 3)
    val featureVector = featureExtractor.extract(normalizedSequence)

    // 3. Run Inference using ONNX Runtime
    OnnxSpeciesPredictor("models/tree_species_model.onnx").use { predictor ->
        val result = predictor.predict(featureVector)

        println("=== INFERENCE RESULT ===")
        println("Predicted Species : ${result.speciesName}")
        println("Confidence Score  : ${"%.2f".format(result.confidence * 100)}%")
    }
}
