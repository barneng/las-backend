package com.las.backend.worker

import com.las.backend.inference.OnnxSpatialPredictor
import com.las.backend.inference.OnnxSpeciesPredictor
import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.InMemoryJobStore
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.LocalFsBlobStore
import com.las.backend.messaging.SequenceFormat
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.io.TempDir
import java.io.ByteArrayInputStream
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AnalysisRunnerTest {

    // Real, bundled ONNX models, exactly as :worker's main.kt constructs them. Species labels
    // come from OnnxSpeciesPredictor.DEFAULT_LABELS.
    private fun newPredictor() = OnnxSpeciesPredictor("models/tree_species_model.onnx")
    private fun newSpatialPredictor() = OnnxSpatialPredictor("models/tree_provenance_model.onnx")

    @Test
    fun `FASTA blob with 3 records completes the job with 3 valid SequenceResults`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            val fasta = """
                >seq1
                ACGTACGTACGT
                >seq2
                TTTTGGGGCCCC
                >seq3
                AAAACCCCGGGG
            """.trimIndent()

            val jobId = "job-fasta"
            val blobKey = "$jobId.seq"
            jobStore.create(jobId)
            blobStore.put(blobKey, ByteArrayInputStream(fasta.toByteArray()))

            runner.run(AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTA))

            val job = jobStore.get(jobId)
            assertNotNull(job)
            assertEquals(JobStatus.COMPLETED, job.status)
            assertEquals(3, job.results.size)
            assertEquals(3, job.sequencesProcessed)
            assertEquals(3, job.totalSequences)
            assertNull(job.error)

            job.results.forEach { result ->
                assertTrue(
                    result.speciesName in OnnxSpeciesPredictor.DEFAULT_LABELS,
                    "unexpected species label: ${result.speciesName}"
                )
                assertTrue(result.confidence in 0.0f..1.0f)
                assertNotNull(result.provenanceLatitude)
                assertNotNull(result.provenanceLongitude)
                assertTrue(result.provenanceLatitude!! in -90.0..90.0)
                assertTrue(result.provenanceLongitude!! in -180.0..180.0)
            }
            assertEquals(listOf("seq1", "seq2", "seq3"), job.results.map { it.sequenceId })
        }
        }
    }

    @Test
    fun `FASTQ blob completes the job with valid SequenceResults`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            val fastq = """
                @seq1
                ACGTACGTACGT
                +
                IIIIIIIIIIII
                @seq2
                GGGGCCCCTTTT
                +
                JJJJJJJJJJJJ
            """.trimIndent()

            val jobId = "job-fastq"
            val blobKey = "$jobId.seq"
            jobStore.create(jobId)
            blobStore.put(blobKey, ByteArrayInputStream(fastq.toByteArray()))

            runner.run(AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTQ))

            val job = jobStore.get(jobId)
            assertNotNull(job)
            assertEquals(JobStatus.COMPLETED, job.status)
            assertEquals(2, job.results.size)
            assertEquals(listOf("seq1", "seq2"), job.results.map { it.sequenceId })
        }
        }
    }

    @Test
    fun `empty blob completes the job successfully with zero results`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            val jobId = "job-empty"
            val blobKey = "$jobId.seq"
            jobStore.create(jobId)
            blobStore.put(blobKey, ByteArrayInputStream(ByteArray(0)))

            runner.run(AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTA))

            val job = jobStore.get(jobId)
            assertNotNull(job)
            // An empty FASTA stream yields zero records (no malformed-input error), so the
            // pipeline completes successfully having processed nothing.
            assertEquals(JobStatus.COMPLETED, job.status)
            assertEquals(0, job.results.size)
            assertEquals(0, job.totalSequences)
        }
        }
    }

    @Test
    fun `corrupt FASTQ blob fails the job with a non-null error`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            // Malformed FASTQ: header line doesn't start with '@' -> FastqReader.read throws
            // IllegalArgumentException while AnalysisRunner is iterating the sequence.
            val corrupt = "not-a-header\nACGT\n+\nIIII"

            val jobId = "job-corrupt"
            val blobKey = "$jobId.seq"
            jobStore.create(jobId)
            blobStore.put(blobKey, ByteArrayInputStream(corrupt.toByteArray()))

            runner.run(AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTQ))

            val job = jobStore.get(jobId)
            assertNotNull(job)
            assertEquals(JobStatus.FAILED, job.status)
            assertNotNull(job.error)
        }
        }
    }

    @Test
    fun `missing blob fails the job with a non-null error`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            val jobId = "job-missing-blob"
            jobStore.create(jobId)
            // Deliberately never put() anything under this key.

            runner.run(AnalysisTask(jobId = jobId, blobKey = "$jobId.seq", format = SequenceFormat.FASTA))

            val job = jobStore.get(jobId)
            assertNotNull(job)
            assertEquals(JobStatus.FAILED, job.status)
            assertNotNull(job.error)
        }
        }
    }

    @Test
    fun `blob is deleted after processing completes`(@TempDir tempDir: Path) = runTest {
        val jobStore = InMemoryJobStore()
        val blobStore = LocalFsBlobStore(tempDir)
        newPredictor().use { predictor ->
        newSpatialPredictor().use { spatialPredictor ->
            val runner = AnalysisRunner(jobStore, blobStore, predictor, spatialPredictor)

            val jobId = "job-cleanup"
            val blobKey = "$jobId.seq"
            jobStore.create(jobId)
            blobStore.put(blobKey, ByteArrayInputStream(">seq1\nACGT".toByteArray()))

            runner.run(AnalysisTask(jobId = jobId, blobKey = blobKey, format = SequenceFormat.FASTA))

            assertTrue(Files.notExists(tempDir.resolve(blobKey)))
        }
        }
    }
}
