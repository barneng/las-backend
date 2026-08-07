package com.las.backend.genotyping

import com.las.backend.pipeline.DnaSequence
import kotlin.math.roundToInt

/**
 * A simple, dependency-free [GenotypeCaller]: for each read, finds its
 * owning locus via a unique k-mer anchor against an index built from the
 * panel's reference contexts, then reads off the base at the locus's known
 * variant position at a fixed offset from that anchor.
 *
 * Deliberately NOT an indel-aware alignment (no Needleman-Wunsch/
 * Smith-Waterman) — it assumes the read matches its locus's reference
 * exactly apart from the single variant base. This is a reasonable first
 * pass for clean amplicon-style reads, but its accuracy on reads with
 * indels near the variant site is unverified. That's exactly why this sits
 * behind [GenotypeCaller]: a more rigorous alignment-based implementation
 * can replace it later without any change to callers or to
 * [GenotypeVectorizer]/[com.las.backend.inference.SpatialPredictor].
 *
 * A read is used for a locus's call only if it anchors unambiguously to
 * exactly one locus and the base at the implied variant position matches
 * either the locus's ref or alt allele; anything else (no anchor found, an
 * anchor shared by multiple loci, a read too short to anchor, a called
 * base that's neither ref nor alt) is silently skipped for that read rather
 * than guessed. A locus with multiple covering reads gets a majority-style
 * dosage (average allele dosage across reads, rounded to the nearest
 * integer 0/1/2); a locus with no usable reads gets a `null` (no-call).
 */
class AnchorAlignmentGenotypeCaller(private val anchorK: Int = 16) : GenotypeCaller {

    private data class KmerHit(val locus: SnpLocus, val refPos: Int)

    private data class Anchor(val locus: SnpLocus, val readPos: Int, val refPos: Int)

    override fun call(reads: Sequence<DnaSequence>, panel: SnpPanel): GenotypeCall {
        val index = buildKmerIndex(panel)
        val calledBasesByLocus = mutableMapOf<String, MutableList<Char>>()

        for (read in reads) {
            val bases = read.bases.uppercase()
            if (bases.length < anchorK) continue

            val anchor = findUniqueAnchor(bases, index) ?: continue
            val variantPosInRead = anchor.readPos + (anchor.locus.variantOffset - anchor.refPos)
            if (variantPosInRead !in bases.indices) continue

            val calledBase = bases[variantPosInRead]
            if (calledBase == anchor.locus.refAllele || calledBase == anchor.locus.altAllele) {
                calledBasesByLocus.getOrPut(anchor.locus.id) { mutableListOf() }.add(calledBase)
            }
        }

        val dosageByLocus = panel.loci.associate { locus ->
            locus.id to dosageFor(locus, calledBasesByLocus[locus.id])
        }
        return GenotypeCall(panelId = panel.id, dosageByLocus = dosageByLocus)
    }

    private fun dosageFor(locus: SnpLocus, calledBases: List<Char>?): Float? {
        if (calledBases.isNullOrEmpty()) return null
        val altFraction = calledBases.count { it == locus.altAllele }.toDouble() / calledBases.size
        return (2.0 * altFraction).roundToInt().coerceIn(0, 2).toFloat()
    }

    /** Scans every k-mer window of [bases]; returns the anchor iff all matching windows agree on
     * a single locus (using the first hit's read/ref positions), or null if none/ambiguous match.
     */
    private fun findUniqueAnchor(bases: String, index: Map<String, KmerHit>): Anchor? {
        var anchor: Anchor? = null
        for (i in 0..bases.length - anchorK) {
            val hit = index[bases.substring(i, i + anchorK)] ?: continue
            if (anchor == null) {
                anchor = Anchor(hit.locus, i, hit.refPos)
            } else if (anchor.locus.id != hit.locus.id) {
                return null // ambiguous: this read anchors to more than one locus
            }
        }
        return anchor
    }

    /** Maps each anchorK-length k-mer of every locus's reference context to that locus + its
     * offset within the reference. A k-mer shared across (or within) loci is dropped — it can
     * never safely be used as an anchor, so it's better absent from the index than misleading.
     */
    private fun buildKmerIndex(panel: SnpPanel): Map<String, KmerHit> {
        val index = HashMap<String, KmerHit?>()
        for (locus in panel.loci) {
            val ref = locus.referenceContext.uppercase()
            if (ref.length < anchorK) continue
            for (i in 0..ref.length - anchorK) {
                val kmer = ref.substring(i, i + anchorK)
                if (index.containsKey(kmer)) {
                    index[kmer] = null
                } else {
                    index[kmer] = KmerHit(locus, i)
                }
            }
        }
        return index.mapNotNull { (kmer, hit) -> hit?.let { kmer to it } }.toMap()
    }
}
