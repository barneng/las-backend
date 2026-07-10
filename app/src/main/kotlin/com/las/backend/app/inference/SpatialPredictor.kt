package com.las.backend.app.inference

/**
 * Decoupling contract for Path B (Geographic Provenance / Origin): spatial
 * regression resolving subtle individual nuclear SNPs to projected GPS
 * coordinates or micro-regions. Implementations own their own model
 * resources and must be closed via [AutoCloseable] when no longer needed.
 */
interface SpatialPredictor : AutoCloseable {
    fun predict(features: FloatArray): ProvenancePrediction
}
