package com.las.backend.app.pipeline

/**
 * Generates a fixed-length k-mer frequency vector for a DNA sequence using
 * sliding-window tokenization. In a real production system, this would be
 * backed by BioKotlin or a custom parser.
 *
 * @param k the k-mer window size; the resulting [featureDimension] is 4^k
 * (all permutations of A, C, G, T of length [k]).
 */
class KmerFeatureExtractor(private val k: Int = 3) : FeatureExtractor {

    private val bases = listOf('A', 'C', 'G', 'T')

    // All possible k-mer permutations, generated deterministically (lexicographic
    // over A, C, G, T), e.g. for k=3: AAA, AAC, AAG, ... TTT (4^k total).
    private val kmers: List<String> = generateKmers(k)

    // Index map for O(1) k-mer -> vector-position lookup rather than List.indexOf.
    private val kmerIndex: Map<String, Int> = kmers.withIndex().associate { (i, kmer) -> kmer to i }

    override val featureDimension: Int = kmers.size

    override fun extract(sequence: DnaSequence): FloatArray {
        val counts = FloatArray(featureDimension)
        val bases = sequence.bases

        // Sliding window over the DNA string.
        for (i in 0..bases.length - k) {
            val window = bases.substring(i, i + k)
            // Skip windows containing ambiguous/non-ACGT bases (e.g. 'N').
            val index = kmerIndex[window] ?: continue
            counts[index] += 1.0f
        }

        // Normalize by sum (guard divide-by-zero for sequences shorter than k
        // or sequences with no valid k-mer windows).
        val sum = counts.sum()
        if (sum > 0) {
            for (i in counts.indices) counts[i] /= sum
        }

        return counts
    }

    private fun generateKmers(k: Int): List<String> {
        var current = listOf("")
        repeat(k) {
            current = current.flatMap { prefix -> bases.map { base -> prefix + base } }
        }
        return current
    }
}
