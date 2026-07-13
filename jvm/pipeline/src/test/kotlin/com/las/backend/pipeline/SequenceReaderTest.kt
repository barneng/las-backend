package com.las.backend.pipeline

import java.io.ByteArrayInputStream
import java.io.InputStream
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

private fun String.asStream(): InputStream = ByteArrayInputStream(toByteArray(Charsets.UTF_8))

class FastaReaderTest {

    private val reader = FastaReader()

    @Test
    fun `parses multiple records with multi-line bodies`() {
        val fasta = """
            >seq1 description one
            ACGT
            ACGT
            >seq2 description two
            TTTT
        """.trimIndent()

        val records = reader.read(fasta.asStream()).toList()

        assertEquals(2, records.size)
        assertEquals(DnaSequence(id = "seq1", bases = "ACGTACGT"), records[0])
        assertEquals(DnaSequence(id = "seq2", bases = "TTTT"), records[1])
    }

    @Test
    fun `header id is text up to first whitespace, description ignored`() {
        val fasta = ">abc123 some description here\nACGT"
        val records = reader.read(fasta.asStream()).toList()
        assertEquals("abc123", records.single().id)
        assertEquals("ACGT", records.single().bases)
    }

    @Test
    fun `header with no description parses cleanly`() {
        val fasta = ">onlyid\nACGT"
        val records = reader.read(fasta.asStream()).toList()
        assertEquals("onlyid", records.single().id)
    }

    @Test
    fun `blank lines between records are ignored`() {
        val fasta = "\n>seq1\n\nACGT\n\n>seq2\nGGGG\n\n"
        val records = reader.read(fasta.asStream()).toList()
        assertEquals(2, records.size)
        assertEquals("ACGT", records[0].bases)
        assertEquals("GGGG", records[1].bases)
    }

    @Test
    fun `empty input yields no records`() {
        val records = reader.read("".asStream()).toList()
        assertTrue(records.isEmpty())
    }

    @Test
    fun `quality is always null for FASTA records`() {
        val records = reader.read(">seq1\nACGT".asStream()).toList()
        assertEquals(null, records.single().quality)
    }

    @Test
    fun `read returns a lazy sequence that can be consumed record-by-record`() {
        val fasta = ">seq1\nACGT\n>seq2\nGGGG\n>seq3\nCCCC"
        val iterator = reader.read(fasta.asStream()).iterator()

        assertTrue(iterator.hasNext())
        assertEquals("seq1", iterator.next().id)
        assertTrue(iterator.hasNext())
        assertEquals("seq2", iterator.next().id)
        assertTrue(iterator.hasNext())
        assertEquals("seq3", iterator.next().id)
        assertFalse(iterator.hasNext())
    }
}

class FastqReaderTest {

    private val reader = FastqReader()

    @Test
    fun `parses 4-line records with @ headers`() {
        val fastq = """
            @seq1 desc
            ACGT
            +
            IIII
            @seq2
            TTTT
            +
            !!!!
        """.trimIndent()

        val records = reader.read(fastq.asStream()).toList()

        assertEquals(2, records.size)
        assertEquals(DnaSequence(id = "seq1", bases = "ACGT", quality = "IIII"), records[0])
        assertEquals(DnaSequence(id = "seq2", bases = "TTTT", quality = "!!!!"), records[1])
    }

    @Test
    fun `header id is text up to first whitespace`() {
        val fastq = "@abc123 some description\nACGT\n+\nIIII"
        val records = reader.read(fastq.asStream()).toList()
        assertEquals("abc123", records.single().id)
    }

    @Test
    fun `malformed record missing @ header throws`() {
        val fastq = "not-a-header\nACGT\n+\nIIII"
        assertFailsWith<IllegalArgumentException> {
            reader.read(fastq.asStream()).toList()
        }
    }

    @Test
    fun `malformed record missing quality line throws`() {
        val fastq = "@seq1\nACGT\n+"
        assertFailsWith<IllegalArgumentException> {
            reader.read(fastq.asStream()).toList()
        }
    }

    @Test
    fun `empty input yields no records`() {
        val records = reader.read("".asStream()).toList()
        assertTrue(records.isEmpty())
    }

    @Test
    fun `read returns a lazy sequence that can be consumed record-by-record`() {
        val fastq = "@seq1\nACGT\n+\nIIII\n@seq2\nGGGG\n+\nJJJJ"
        val iterator = reader.read(fastq.asStream()).iterator()

        assertTrue(iterator.hasNext())
        assertEquals("seq1", iterator.next().id)
        assertTrue(iterator.hasNext())
        assertEquals("seq2", iterator.next().id)
        assertFalse(iterator.hasNext())
    }
}
