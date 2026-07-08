package com.las.backend.app

import kotlinx.coroutines.runBlocking
import com.las.backend.service

/**
 * Generates a simple k-mer frequency array for a DNA sequence.
 * In a real production system, this would be backed by BioKotlin or a custom parser.
 */
fun generateKmerVector(dnaSequence: String, k: Int = 3): FloatArray {
    val bases = listOf('A', 'C', 'G', 'T')

    // Generate all possible 3-mer permutations: AAA, AAC, AAG, ... TTT (64 total)
    val kmers = mutableListOf<String>()
    for (i in bases) for (j in bases) for (l in bases) {
        kmers.add("$i$j$l")
    }

    val counts = FloatArray(kmers.size)
    val cleanSeq = dnaSequence.uppercase()

    // Sliding window over DNA string
    for (i in 0..cleanSeq.length - k) {
        val subSeq = cleanSeq.substring(i, i + k)
        val index = kmers.indexOf(subSeq)
        if (index != -1) {
            counts[index] += 1.0f
        }
    }

    // L2 Normalize array
    val sum = counts.sum()
    if (sum > 0) {
        for (i in counts.indices) counts[i] /= sum
    }

    return counts
}

fun main() = runBlocking {
    val sampleDna = "ATCGGCTAAGCTAGCAGGCTAGCTAGGCTAGCTAGCTGATCGATCGATC"

    println("Processing Sequence... Length: ${sampleDna.length} bases")

    // 1. Vectorize Sequence in Kotlin
    val featureVector = generateKmerVector(sampleDna, k = 3)

    // 2. Run Inference using ONNX Runtime
    TreeModelInference("models/tree_species_model.onnx").use { predictor ->
        val result = predictor.predictSpecies(featureVector)

        println("=== INFERENCE RESULT ===")
        println("Predicted Species : ${result.speciesName}")
        println("Confidence Score  : ${"%.2f".format(result.confidence * 100)}%")
    }
}