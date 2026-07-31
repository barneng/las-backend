package com.las.backend.inference

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class OnnxSpatialPredictorTest {

    // Real, bundled synthetic model (jvm/inference/src/main/resources/models/tree_provenance_model.onnx),
    // loaded from the classpath exactly as production code does.
    private fun newPredictor() = OnnxSpatialPredictor("models/tree_provenance_model.onnx")

    // Fixed 64-dim feature vector (matches KmerFeatureExtractor(k=3).featureDimension) so we don't
    // need :pipeline as a test dependency here; a plausible L1-normalized k-mer-frequency-shaped
    // vector is enough to exercise the ONNX Runtime call path deterministically.
    private fun fixedFeatures(): FloatArray {
        val features = FloatArray(64)
        features[6] = 0.5f   // ACG
        features[24] = 0.25f // CGA
        features[33] = 0.25f // GAC
        return features
    }

    @Test
    fun `predict returns a coordinate within valid WGS84 bounds`() {
        newPredictor().use { predictor ->
            val prediction = predictor.predict(fixedFeatures())
            assertTrue(
                prediction.coordinate.latitude in -90.0..90.0,
                "latitude out of bounds: ${prediction.coordinate.latitude}"
            )
            assertTrue(
                prediction.coordinate.longitude in -180.0..180.0,
                "longitude out of bounds: ${prediction.coordinate.longitude}"
            )
        }
    }

    @Test
    fun `predict is deterministic across repeated calls with the same input`() {
        newPredictor().use { predictor ->
            val first = predictor.predict(fixedFeatures())
            val second = predictor.predict(fixedFeatures())
            assertEquals(first.coordinate, second.coordinate)
        }
    }

    @Test
    fun `predict is deterministic across two independent predictor instances`() {
        newPredictor().use { predictorA ->
            newPredictor().use { predictorB ->
                val a = predictorA.predict(fixedFeatures())
                val b = predictorB.predict(fixedFeatures())
                assertEquals(a.coordinate, b.coordinate)
            }
        }
    }

    @Test
    fun `different feature vectors are handled without error and stay within valid bounds`() {
        newPredictor().use { predictor ->
            val allZero = FloatArray(64)
            val prediction = predictor.predict(allZero)
            assertTrue(prediction.coordinate.latitude in -90.0..90.0)
            assertTrue(prediction.coordinate.longitude in -180.0..180.0)
        }
    }

    @Test
    fun `resource not found throws IllegalStateException`() {
        var thrown: Throwable? = null
        try {
            OnnxSpatialPredictor("models/does-not-exist.onnx")
        } catch (e: Throwable) {
            thrown = e
        }
        assertTrue(thrown is IllegalStateException, "expected IllegalStateException but got $thrown")
    }
}
