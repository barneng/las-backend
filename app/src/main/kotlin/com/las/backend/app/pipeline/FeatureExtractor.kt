package com.las.backend.app.pipeline

/**
 * Decoupling contract for turning a [DnaSequence] into a fixed-length numeric
 * feature vector suitable for feeding into an ONNX model. Implementations can
 * range from simple k-mer frequency counts to dense genomic embeddings
 * (e.g. DNABERT) without changing any downstream inference code.
 */
interface FeatureExtractor {
    /** The fixed length of the [FloatArray] produced by [extract]. */
    val featureDimension: Int

    /** Converts a single sequence into a feature vector of length [featureDimension]. */
    fun extract(sequence: DnaSequence): FloatArray
}
