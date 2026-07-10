package com.las.backend.app.inference

/**
 * Decoupling contract for Path A (Species Identification): categorical
 * classification over regional markers (e.g. chloroplast genes rbcL, matK,
 * or nuclear ITS). Implementations own their own model resources and must be
 * closed via [AutoCloseable] when no longer needed.
 */
interface SpeciesPredictor : AutoCloseable {
    fun predict(features: FloatArray): SpeciesPrediction
}
