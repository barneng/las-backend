package com.las.backend.inference

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue
import kotlin.test.assertContains

class OnnxSpeciesPredictorTest {

    // Real, bundled synthetic model (jvm/inference/src/main/resources/models/tree_species_model.onnx),
    // loaded from the classpath exactly as production code does.
    private fun newPredictor() = OnnxSpeciesPredictor("models/tree_species_model.onnx")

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
    fun `predict returns a label from the known species classes`() {
        newPredictor().use { predictor ->
            val prediction = predictor.predict(fixedFeatures())
            assertContains(OnnxSpeciesPredictor.DEFAULT_LABELS, prediction.speciesName)
        }
    }

    @Test
    fun `predict returns a confidence between 0 and 1 inclusive`() {
        newPredictor().use { predictor ->
            val prediction = predictor.predict(fixedFeatures())
            assertTrue(prediction.confidence in 0.0f..1.0f, "confidence was ${prediction.confidence}")
        }
    }

    @Test
    fun `predict is deterministic across repeated calls with the same input`() {
        newPredictor().use { predictor ->
            val first = predictor.predict(fixedFeatures())
            val second = predictor.predict(fixedFeatures())
            assertEquals(first.speciesName, second.speciesName)
            assertEquals(first.confidence, second.confidence)
        }
    }

    @Test
    fun `predict is deterministic across two independent predictor instances`() {
        newPredictor().use { predictorA ->
            newPredictor().use { predictorB ->
                val a = predictorA.predict(fixedFeatures())
                val b = predictorB.predict(fixedFeatures())
                assertEquals(a.speciesName, b.speciesName)
                assertEquals(a.confidence, b.confidence)
            }
        }
    }

    @Test
    fun `different feature vectors are handled without error and stay within valid bounds`() {
        newPredictor().use { predictor ->
            val allZero = FloatArray(64)
            val prediction = predictor.predict(allZero)
            assertContains(OnnxSpeciesPredictor.DEFAULT_LABELS, prediction.speciesName)
            assertTrue(prediction.confidence in 0.0f..1.0f)
        }
    }

    @Test
    fun `resource not found throws IllegalStateException`() {
        var thrown: Throwable? = null
        try {
            OnnxSpeciesPredictor("models/does-not-exist.onnx")
        } catch (e: Throwable) {
            thrown = e
        }
        assertTrue(thrown is IllegalStateException, "expected IllegalStateException but got $thrown")
    }
}
