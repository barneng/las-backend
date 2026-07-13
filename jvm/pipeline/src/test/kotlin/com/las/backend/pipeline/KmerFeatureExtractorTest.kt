package com.las.backend.pipeline

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class KmerFeatureExtractorTest {

    @Test
    fun `feature dimension is 4 pow k`() {
        assertEquals(64, KmerFeatureExtractor(k = 3).featureDimension)
        assertEquals(16, KmerFeatureExtractor(k = 2).featureDimension)
        assertEquals(4, KmerFeatureExtractor(k = 1).featureDimension)
    }

    @Test
    fun `kmers are enumerated in lexicographic ACGT order`() {
        // The extractor doesn't expose its internal kmer list directly, so we infer the ordering
        // by feeding single-occurrence sequences and checking which index lights up. AAA must be
        // index 0, AAC index 1, and TTT the very last index (63) for k=3.
        val extractor = KmerFeatureExtractor(k = 3)

        val aaa = extractor.extract(DnaSequence(id = "s", bases = "AAA"))
        assertEquals(1.0f, aaa[0])

        val aac = extractor.extract(DnaSequence(id = "s", bases = "AAC"))
        assertEquals(1.0f, aac[1])

        val ttt = extractor.extract(DnaSequence(id = "s", bases = "TTT"))
        assertEquals(1.0f, ttt[63])
    }

    @Test
    fun `golden vector for ACGACG k=3`() {
        // Hand-derived golden vector — this anchors Kotlin/Python feature parity (see
        // python/training/test_kmer.py, which must produce the identical vector).
        //
        // Sequence: A C G A C G (length 6), k=3 -> sliding windows at i=0..3:
        //   i=0: ACG
        //   i=1: CGA
        //   i=2: GAC
        //   i=3: ACG
        // Raw counts: ACG=2, CGA=1, GAC=1 (sum=4).
        // L1-normalized: ACG=0.5, CGA=0.25, GAC=0.25, everything else 0.
        //
        // Lexicographic (A<C<G<T) index of a k-mer is its base-4 value with A=0,C=1,G=2,T=3:
        //   ACG -> A(0)*16 + C(1)*4 + G(2)*1 = 6
        //   CGA -> C(1)*16 + G(2)*4 + A(0)*1 = 24
        //   GAC -> G(2)*16 + A(0)*4 + C(1)*1 = 33
        val expected = FloatArray(64)
        expected[6] = 0.5f   // ACG
        expected[24] = 0.25f // CGA
        expected[33] = 0.25f // GAC

        val extractor = KmerFeatureExtractor(k = 3)
        val actual = extractor.extract(DnaSequence(id = "golden", bases = "ACGACG"))

        assertEquals(expected.toList(), actual.toList())
    }

    @Test
    fun `sliding window skips windows containing non-ACGT characters`() {
        val extractor = KmerFeatureExtractor(k = 3)
        // "ACNGT" windows: ACN (skip, has N), CNG (skip), NGT (skip) -> all windows touch the N.
        val allSkipped = extractor.extract(DnaSequence(id = "s", bases = "ACNGT"))
        assertEquals(0.0f, allSkipped.sum())

        // "ACGNTTT" windows: ACG (valid), CGN (skip), GNT (skip), NTT (skip), TTT (valid).
        val mixed = extractor.extract(DnaSequence(id = "s", bases = "ACGNTTT"))
        assertEquals(0.5f, mixed[6])  // ACG
        assertEquals(0.5f, mixed[63]) // TTT
        assertTrue(kotlin.math.abs(1.0f - mixed.sum()) <= 1e-6f)
    }

    @Test
    fun `sequence shorter than k produces all-zero vector`() {
        val extractor = KmerFeatureExtractor(k = 3)
        val tooShort = extractor.extract(DnaSequence(id = "s", bases = "AC"))
        assertTrue(tooShort.all { it == 0.0f })
    }

    @Test
    fun `empty sequence produces all-zero vector`() {
        val extractor = KmerFeatureExtractor(k = 3)
        val empty = extractor.extract(DnaSequence(id = "s", bases = ""))
        assertTrue(empty.all { it == 0.0f })
        assertEquals(64, empty.size)
    }

    @Test
    fun `all-N sequence produces all-zero vector since no window matches an index`() {
        val extractor = KmerFeatureExtractor(k = 3)
        val allN = extractor.extract(DnaSequence(id = "s", bases = "NNNNNN"))
        assertTrue(allN.all { it == 0.0f })
    }

    @Test
    fun `output is L1-normalized and sums to 1 when at least one valid window exists`() {
        val extractor = KmerFeatureExtractor(k = 3)
        val vector = extractor.extract(DnaSequence(id = "s", bases = "ACGTACGTACGT"))
        val sum = vector.sum()
        assertTrue(sum in 0.999f..1.001f, "expected sum ~1.0 but was $sum")
    }
}
