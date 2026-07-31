package com.las.backend.worker

import com.las.backend.inference.SpatialPredictor
import com.las.backend.inference.SpeciesPredictor
import com.las.backend.messaging.AnalysisTask
import com.las.backend.messaging.BlobStore
import com.las.backend.messaging.JobStatus
import com.las.backend.messaging.JobStore
import com.las.backend.messaging.SequenceFormat
import com.las.backend.messaging.SequenceResult
import com.las.backend.pipeline.FastaReader
import com.las.backend.pipeline.FastqReader
import com.las.backend.pipeline.KmerFeatureExtractor
import com.las.backend.pipeline.SequenceQc
import com.las.backend.pipeline.SequenceReader
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.yield
import org.slf4j.LoggerFactory

/**
 * The actual analysis pipeline: given an [AnalysisTask], opens the blob it points at via
 * [BlobStore], streams it through the right [SequenceReader] -> [SequenceQc] ->
 * [KmerFeatureExtractor] -> [SpeciesPredictor] + [SpatialPredictor] (Path A and Path B), updating
 * [JobStore] as it goes.
 *
 * This is a direct move of what used to be `InProcessDispatcher.process` in :api — the pipeline
 * logic itself is unchanged, it just now runs inside a K8s worker pod instead of the API process,
 * driven by [JobConsumer] instead of an in-process coroutine launch.
 */
class AnalysisRunner(
    private val jobStore: JobStore,
    private val blobStore: BlobStore,
    private val speciesPredictor: SpeciesPredictor,
    private val spatialPredictor: SpatialPredictor,
    private val k: Int = 3
) {
    private val logger = LoggerFactory.getLogger(AnalysisRunner::class.java)

    private val readers: Map<SequenceFormat, SequenceReader> = mapOf(
        SequenceFormat.FASTA to FastaReader(),
        SequenceFormat.FASTQ to FastqReader()
    )

    private val featureExtractor = KmerFeatureExtractor(k = k)

    suspend fun run(task: AnalysisTask) {
        jobStore.updateStatus(task.jobId, JobStatus.RUNNING)
        var processed = 0
        try {
            val reader = readers.getValue(task.format)
            blobStore.openStream(task.blobKey).use { input ->
                for (raw in reader.read(input)) {
                    val normalized = SequenceQc.normalize(raw)
                    if (!SequenceQc.isAcceptable(normalized)) {
                        continue
                    }

                    val features = featureExtractor.extract(normalized)
                    val prediction = speciesPredictor.predict(features)
                    val provenance = spatialPredictor.predict(features)

                    jobStore.appendResult(
                        task.jobId,
                        SequenceResult(
                            sequenceId = normalized.id,
                            speciesName = prediction.speciesName,
                            confidence = prediction.confidence,
                            provenanceLatitude = provenance.coordinate.latitude,
                            provenanceLongitude = provenance.coordinate.longitude,
                            provenanceConfidence = provenance.confidence
                        )
                    )
                    processed += 1
                    jobStore.recordProgress(task.jobId, processed)

                    // Cooperative yield so a very large upload doesn't monopolize the worker.
                    yield()
                }
            }
            jobStore.recordProgress(task.jobId, processed, totalSequences = processed)
            jobStore.updateStatus(task.jobId, JobStatus.COMPLETED)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logger.error("Job ${task.jobId} failed after $processed sequence(s)", e)
            jobStore.fail(task.jobId, e.message ?: e::class.simpleName ?: "Unknown error")
        } finally {
            try {
                blobStore.delete(task.blobKey)
            } catch (e: Exception) {
                logger.warn("Failed to delete blob ${task.blobKey}", e)
            }
        }
    }
}
