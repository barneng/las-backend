package com.las.backend.genotyping

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class GenotypeVectorizerTest {

    private val locusA = SnpLocus("LOCUS_A", "AAAAAAAA", 0, 'A', 'T')
    private val locusB = SnpLocus("LOCUS_B", "CCCCCCCC", 0, 'C', 'G')
    private val panel = SnpPanel(id = "test-panel-v1", species = "Test species", loci = listOf(locusA, locusB))

    @Test
    fun `vectorizes calls in panel locus order`() {
        val call = GenotypeCall(panelId = panel.id, dosageByLocus = mapOf("LOCUS_A" to 2.0f, "LOCUS_B" to 0.0f))
        val vectorizer = GenotypeVectorizer(panel, locusMeanDosage = emptyMap())

        val vector = vectorizer.vectorize(call)

        assertEquals(2, vector.size)
        assertEquals(2.0f, vector[0]) // LOCUS_A, first in panel order
        assertEquals(0.0f, vector[1]) // LOCUS_B, second in panel order
    }

    @Test
    fun `imputes a no-call locus with its training-set mean dosage`() {
        val call = GenotypeCall(panelId = panel.id, dosageByLocus = mapOf("LOCUS_A" to 2.0f, "LOCUS_B" to null))
        val vectorizer = GenotypeVectorizer(panel, locusMeanDosage = mapOf("LOCUS_B" to 0.6f))

        val vector = vectorizer.vectorize(call)

        assertEquals(2.0f, vector[0])
        assertEquals(0.6f, vector[1])
    }

    @Test
    fun `falls back to zero when a locus is missing from both the call and the stats`() {
        val call = GenotypeCall(panelId = panel.id, dosageByLocus = mapOf("LOCUS_A" to 2.0f))
        val vectorizer = GenotypeVectorizer(panel, locusMeanDosage = emptyMap())

        val vector = vectorizer.vectorize(call)

        assertEquals(0.0f, vector[1])
    }

    @Test
    fun `rejects a call from a mismatched panel`() {
        val call = GenotypeCall(panelId = "some-other-panel-v2", dosageByLocus = emptyMap())
        val vectorizer = GenotypeVectorizer(panel, locusMeanDosage = emptyMap())

        assertFailsWith<IllegalArgumentException> { vectorizer.vectorize(call) }
    }
}
