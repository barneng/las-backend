package com.las.backend.app.pipeline

/**
 * A single DNA record parsed from a FASTA or FASTQ source.
 *
 * @param id the record identifier (e.g. the text following '>' in FASTA, or '@' in FASTQ).
 * @param bases the raw nucleotide string.
 * @param quality optional Phred quality string (FASTQ only); null for FASTA records.
 */
data class DnaSequence(
    val id: String,
    val bases: String,
    val quality: String? = null
)
