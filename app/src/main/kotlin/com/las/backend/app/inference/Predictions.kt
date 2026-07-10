package com.las.backend.app.inference

/** Result of a species classification (Path A). */
data class SpeciesPrediction(
    val speciesName: String,
    val confidence: Float
)

/** A geographic coordinate expressed in decimal degrees (WGS84). */
data class GeoCoordinate(
    val latitude: Double,
    val longitude: Double
)

/** Result of a geographic provenance / origin regression (Path B). */
data class ProvenancePrediction(
    val coordinate: GeoCoordinate,
    val confidence: Float = 1.0f
)
