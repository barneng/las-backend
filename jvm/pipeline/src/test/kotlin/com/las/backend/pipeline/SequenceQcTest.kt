package com.las.backend.pipeline

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class SequenceQcTest {

    @Test
    fun `normalize uppercases bases`() {
        val result = SequenceQc.normalize(DnaSequence(id = "s", bases = "acgt"))
        assertEquals("ACGT", result.bases)
    }

    @Test
    fun `normalize strips whitespace`() {
        val result = SequenceQc.normalize(DnaSequence(id = "s", bases = "AC GT\nAC\tGT "))
        assertEquals("ACGTACGT", result.bases)
    }

    @Test
    fun `normalize maps non-ACGT characters to N`() {
        val result = SequenceQc.normalize(DnaSequence(id = "s", bases = "ACXGTU-"))
        assertEquals("ACNGTNN", result.bases)
    }

    @Test
    fun `normalize preserves id and quality`() {
        val result = SequenceQc.normalize(DnaSequence(id = "myid", bases = "acgt", quality = "IIII"))
        assertEquals("myid", result.id)
        assertEquals("IIII", result.quality)
    }

    @Test
    fun `normalize on empty sequence yields empty bases`() {
        val result = SequenceQc.normalize(DnaSequence(id = "s", bases = ""))
        assertEquals("", result.bases)
    }

    @Test
    fun `isAcceptable defaults to minLength 1`() {
        assertTrue(SequenceQc.isAcceptable(DnaSequence(id = "s", bases = "A")))
        assertFalse(SequenceQc.isAcceptable(DnaSequence(id = "s", bases = "")))
    }

    @Test
    fun `isAcceptable respects an explicit minLength`() {
        val seq = DnaSequence(id = "s", bases = "ACG")
        assertTrue(SequenceQc.isAcceptable(seq, minLength = 3))
        assertFalse(SequenceQc.isAcceptable(seq, minLength = 4))
    }
}
