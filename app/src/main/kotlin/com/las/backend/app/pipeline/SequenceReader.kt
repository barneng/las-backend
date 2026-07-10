package com.las.backend.app.pipeline

import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader

/**
 * Decoupling contract for parsing raw genomic file formats (FASTA/FASTQ) into
 * a stream of [DnaSequence] records. Implementations must read lazily so that
 * large files can be processed without loading the entire contents into memory.
 */
interface SequenceReader {
    /**
     * Parses [input] into a lazily-evaluated sequence of records. The returned
     * [Sequence] must be consumed record-by-record; it should not eagerly
     * materialize the whole stream.
     */
    fun read(input: InputStream): Sequence<DnaSequence>
}

/**
 * Parses multi-line FASTA records of the form:
 * ```
 * >id optional description
 * ACGT...
 * ACGT...
 * ```
 * The record `id` is the text immediately following '>' up to the first
 * whitespace character; any remaining text on the header line is treated as
 * an ignored description.
 */
class FastaReader : SequenceReader {
    override fun read(input: InputStream): Sequence<DnaSequence> = sequence {
        val reader = BufferedReader(InputStreamReader(input))
        var currentId: String? = null
        val currentBases = StringBuilder()

        fun buildRecord(): DnaSequence? {
            val id = currentId ?: return null
            return DnaSequence(id = id, bases = currentBases.toString())
        }

        reader.useLines { lines ->
            for (rawLine in lines) {
                val line = rawLine.trim()
                if (line.isEmpty()) continue

                if (line.startsWith(">")) {
                    // Flush the previous record (if any) before starting a new one.
                    buildRecord()?.let { yield(it) }
                    currentId = line.removePrefix(">").trim().substringBefore(' ').substringBefore('\t')
                    currentBases.clear()
                } else {
                    currentBases.append(line)
                }
            }
            // Flush the final record after the stream is exhausted.
            buildRecord()?.let { yield(it) }
        }
    }
}

/**
 * Parses 4-line FASTQ records of the form:
 * ```
 * @id optional description
 * ACGT...
 * +
 * quality string
 * ```
 */
class FastqReader : SequenceReader {
    override fun read(input: InputStream): Sequence<DnaSequence> = sequence {
        val reader = BufferedReader(InputStreamReader(input))
        reader.useLines { lines ->
            val iterator = lines.iterator()
            while (iterator.hasNext()) {
                val header = iterator.next().trim()
                if (header.isEmpty()) continue
                require(header.startsWith("@")) { "Malformed FASTQ record: expected '@' header, got '$header'" }

                val id = header.removePrefix("@").trim().substringBefore(' ').substringBefore('\t')
                require(iterator.hasNext()) { "Malformed FASTQ record '$id': missing sequence line" }
                val bases = iterator.next().trim()

                require(iterator.hasNext()) { "Malformed FASTQ record '$id': missing '+' separator line" }
                iterator.next() // '+' separator line, optionally repeating the id; not needed.

                require(iterator.hasNext()) { "Malformed FASTQ record '$id': missing quality line" }
                val quality = iterator.next().trim()

                yield(DnaSequence(id = id, bases = bases, quality = quality))
            }
        }
    }
}
