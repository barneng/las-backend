package com.las.backend.genotyping

import kotlinx.serialization.Serializable

/**
 * A single targeted SNP locus: a short reference flanking sequence and the
 * position of the variant within it. [referenceContext] is deliberately
 * short (tens to a couple hundred bases) — this models a targeted-panel
 * approach (e.g. amplicon/probe-based genotyping), not whole-genome
 * alignment.
 */
@Serializable
data class SnpLocus(
    val id: String,
    val referenceContext: String,
    val variantOffset: Int,
    val refAllele: Char,
    val altAllele: Char,
)

/**
 * A named, versioned collection of loci a genotype-based model was trained
 * against. This is the seam that makes the genotyping architecture adaptable
 * to any future data source: a panel is plain data (loaded from a JSON
 * resource via [SnpPanelLoader]), not code — swapping in a different locus
 * set (a different probe panel, a different species, eventually real Polish
 * provenance data in whatever format it arrives) never requires touching
 * [GenotypeCaller] or anything downstream, only producing a new panel file
 * (and a model retrained against it).
 */
@Serializable
data class SnpPanel(
    val id: String,
    val species: String,
    val loci: List<SnpLocus>,
)
