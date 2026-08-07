package com.las.backend.genotyping

import java.io.ByteArrayInputStream
import kotlin.test.Test
import kotlin.test.assertEquals

class SnpPanelLoaderTest {

    @Test
    fun `round-trips a panel from JSON`() {
        val jsonText = """
            {
              "id": "test-panel-v1",
              "species": "Quercus robur",
              "loci": [
                {
                  "id": "LOCUS_A",
                  "referenceContext": "TTGGCATCGACTTAGGCATTG",
                  "variantOffset": 10,
                  "refAllele": "C",
                  "altAllele": "T"
                }
              ]
            }
        """.trimIndent()

        val panel = SnpPanelLoader.load(ByteArrayInputStream(jsonText.toByteArray()))

        assertEquals("test-panel-v1", panel.id)
        assertEquals("Quercus robur", panel.species)
        assertEquals(1, panel.loci.size)
        assertEquals("LOCUS_A", panel.loci[0].id)
        assertEquals(10, panel.loci[0].variantOffset)
        assertEquals('C', panel.loci[0].refAllele)
        assertEquals('T', panel.loci[0].altAllele)
    }

    @Test
    fun `ignores unknown fields for forward compatibility`() {
        val jsonText = """
            {
              "id": "test-panel-v1",
              "species": "Quercus robur",
              "sourceDataset": "some-future-field-not-in-the-data-class",
              "loci": []
            }
        """.trimIndent()

        val panel = SnpPanelLoader.load(ByteArrayInputStream(jsonText.toByteArray()))
        assertEquals("test-panel-v1", panel.id)
        assertEquals(0, panel.loci.size)
    }

    @Test
    fun `loadFromClasspath throws a clear error when the resource is missing`() {
        val exception = kotlin.test.assertFailsWith<IllegalStateException> {
            SnpPanelLoader.loadFromClasspath("models/does-not-exist-panel.json")
        }
        assertEquals(
            "SNP panel resource not found on classpath: models/does-not-exist-panel.json",
            exception.message,
        )
    }
}

class LocusStatsLoaderTest {

    @Test
    fun `round-trips locus mean dosages from JSON`() {
        val jsonText = """{"LOCUS_A": 0.8, "LOCUS_B": 1.2}"""
        val stats = LocusStatsLoader.load(ByteArrayInputStream(jsonText.toByteArray()))

        assertEquals(0.8f, stats["LOCUS_A"])
        assertEquals(1.2f, stats["LOCUS_B"])
    }
}
