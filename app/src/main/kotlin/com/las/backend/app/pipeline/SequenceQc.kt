package com.las.backend.app.pipeline

/**
 * Quality-control and normalization helpers applied to raw [DnaSequence] records
 * prior to feature extraction. Keeping this logic pure (no I/O, no mutation of
 * inputs) makes it trivial to unit test and to slot into any pipeline stage.
 */
object SequenceQc {

    private val VALID_BASES = charArrayOf('A', 'C', 'G', 'T')

    /**
     * Normalizes a [DnaSequence] by:
     *  - uppercasing all bases,
     *  - stripping whitespace,
     *  - mapping any character outside A/C/G/T to 'N' (ambiguous/unknown base).
     */
    fun normalize(seq: DnaSequence): DnaSequence {
        val cleaned = seq.bases
            .filterNot { it.isWhitespace() }
            .uppercase()
            .map { base -> if (base in VALID_BASES) base else 'N' }
            .joinToString("")

        return seq.copy(bases = cleaned)
    }

    /**
     * A sequence is acceptable for downstream processing if it has at least
     * [minLength] bases. Callers may layer additional checks (e.g. max
     * ambiguous-base ratio) on top of this baseline.
     */
    fun isAcceptable(seq: DnaSequence, minLength: Int = 1): Boolean {
        return seq.bases.length >= minLength
    }
}
