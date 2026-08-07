package com.las.backend.genotyping

/**
 * Turns a [GenotypeCall] into the fixed-length [FloatArray] that
 * [com.las.backend.inference.SpatialPredictor.predict] already expects —
 * no changes needed on the inference side, which is already generic over
 * `FloatArray` regardless of what produced it.
 *
 * Ordered by [panel]'s locus order (must match the order the model was
 * trained on). No-calls are imputed with [locusMeanDosage] — the
 * training-set per-locus mean dosage, shipped alongside the panel and model
 * via [LocusStatsLoader] — mirroring
 * `python/training/forgenius_source.py`'s `_mean_impute`. A locus missing
 * from [locusMeanDosage] entirely (stats file out of sync with the panel)
 * falls back to 0, matching Python's behavior for an all-NaN column.
 */
class GenotypeVectorizer(
    private val panel: SnpPanel,
    private val locusMeanDosage: Map<String, Float>,
) {
    fun vectorize(call: GenotypeCall): FloatArray {
        require(call.panelId == panel.id) {
            "GenotypeCall panelId '${call.panelId}' does not match this vectorizer's panel '${panel.id}'"
        }
        return FloatArray(panel.loci.size) { i ->
            val locus = panel.loci[i]
            call.dosageByLocus[locus.id] ?: locusMeanDosage[locus.id] ?: 0f
        }
    }
}
