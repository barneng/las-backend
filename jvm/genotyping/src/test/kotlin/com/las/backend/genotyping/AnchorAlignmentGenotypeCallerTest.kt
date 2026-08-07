package com.las.backend.genotyping

import com.las.backend.pipeline.DnaSequence
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class AnchorAlignmentGenotypeCallerTest {

    // Two loci with distinct reference contexts (no shared 8-mers), each 21bp with the variant
    // at offset 10. A third locus with no reads ever targeting it, to exercise the no-call path.
    private val locusA = SnpLocus(
        id = "LOCUS_A",
        referenceContext = "TTGGCATCGA" + "C" + "TTAGGCATTG", // variant at index 10
        variantOffset = 10,
        refAllele = 'C',
        altAllele = 'T',
    )
    private val locusB = SnpLocus(
        id = "LOCUS_B",
        referenceContext = "GGCCTAGCTA" + "A" + "CGGATCCGTA", // variant at index 10
        variantOffset = 10,
        refAllele = 'A',
        altAllele = 'G',
    )
    private val locusC = SnpLocus(
        id = "LOCUS_C",
        referenceContext = "ACACACACAC" + "G" + "GTGTGTGTGT", // variant at index 10; never read-covered below
        variantOffset = 10,
        refAllele = 'G',
        altAllele = 'C',
    )
    private val panel = SnpPanel(id = "test-panel-v1", species = "Test species", loci = listOf(locusA, locusB, locusC))

    private val caller = AnchorAlignmentGenotypeCaller(anchorK = 8)

    private fun read(id: String, bases: String) = DnaSequence(id = id, bases = bases)

    @Test
    fun `calls homozygous ref from a single matching read`() {
        val refRead = read("r1", locusA.referenceContext) // exact copy: base at offset 10 is 'C' (ref)
        val call = caller.call(sequenceOf(refRead), panel)

        assertEquals(panel.id, call.panelId)
        assertEquals(0.0f, call.dosageByLocus[locusA.id])
    }

    @Test
    fun `calls homozygous alt from a single matching read`() {
        val altBases = locusA.referenceContext.toCharArray().also { it[10] = 'T' }.concatToString()
        val call = caller.call(sequenceOf(read("r1", altBases)), panel)

        assertEquals(2.0f, call.dosageByLocus[locusA.id])
    }

    @Test
    fun `heterozygous dosage averages ref and alt reads`() {
        val refRead = read("r1", locusA.referenceContext)
        val altBases = locusA.referenceContext.toCharArray().also { it[10] = 'T' }.concatToString()
        val altRead = read("r2", altBases)

        val call = caller.call(sequenceOf(refRead, altRead), panel)

        assertEquals(1.0f, call.dosageByLocus[locusA.id])
    }

    @Test
    fun `locus with no covering reads is a no-call`() {
        val refRead = read("r1", locusA.referenceContext)
        val call = caller.call(sequenceOf(refRead), panel)

        assertNull(call.dosageByLocus[locusC.id])
    }

    @Test
    fun `ambiguous read matching multiple loci is skipped for all loci`() {
        // First 10bp of locus A's reference + last 10bp of locus B's reference: contains
        // unambiguous 8-mer anchors for BOTH loci within a single read.
        val chimera = locusA.referenceContext.substring(0, 10) + locusB.referenceContext.substring(11)
        val call = caller.call(sequenceOf(read("chimera", chimera)), panel)

        assertNull(call.dosageByLocus[locusA.id])
        assertNull(call.dosageByLocus[locusB.id])
    }

    @Test
    fun `read matching no locus is skipped`() {
        val unrelated = read("junk", "AAAAAAAAAAAAAAAAAAAAA")
        val call = caller.call(sequenceOf(unrelated), panel)

        assertNull(call.dosageByLocus[locusA.id])
        assertNull(call.dosageByLocus[locusB.id])
        assertNull(call.dosageByLocus[locusC.id])
    }

    @Test
    fun `read shorter than anchor length is skipped without error`() {
        val tooShort = read("short", "ACGT")
        val call = caller.call(sequenceOf(tooShort), panel)

        assertNull(call.dosageByLocus[locusA.id])
    }

    @Test
    fun `a read whose called base is neither ref nor alt is skipped`() {
        val weirdBases = locusA.referenceContext.toCharArray().also { it[10] = 'N' }.concatToString()
        val call = caller.call(sequenceOf(read("weird", weirdBases)), panel)

        assertNull(call.dosageByLocus[locusA.id])
    }
}
