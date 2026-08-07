package com.las.backend.genotyping

import com.las.backend.pipeline.DnaSequence

/**
 * The outcome of calling genotypes for one biological sample against one
 * [SnpPanel]: an additive dosage (0 = homozygous ref, 1 = heterozygous,
 * 2 = homozygous alt) per locus, or `null` where no confident call could be
 * made (no covering reads, or only ambiguous ones).
 */
data class GenotypeCall(
    val panelId: String,
    val dosageByLocus: Map<String, Float?>,
)

/**
 * Decoupling contract for turning raw reads into genotype calls against a
 * given [SnpPanel]. This is the seam that makes the architecture adaptable
 * to any future data source or calling method: [AnalysisRunner]-equivalent
 * callers only ever depend on this interface, never on how a particular
 * implementation gets from reads to genotypes. A future implementation
 * could do proper indel-aware alignment, or — if incoming data arrives as
 * already-called genotypes with no raw reads at all — simply parse them
 * directly, without changing anything upstream or downstream.
 */
interface GenotypeCaller {
    /**
     * Consumes ALL reads belonging to one biological sample (unlike Path
     * A's species classifier, which scores one [DnaSequence] independently
     * at a time — a single targeted locus's genotype can only be called
     * from reads that actually cover it, and a real sample is expected to
     * contain many reads spread across many loci) and calls a dosage at
     * each locus in [panel].
     */
    fun call(reads: Sequence<DnaSequence>, panel: SnpPanel): GenotypeCall
}
