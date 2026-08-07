description = "SNP-panel-based genotype calling: pluggable interfaces so any future locus panel " +
    "and calling method can plug into Path B inference without changing the rest of the pipeline."

plugins {
    // Version pinned literally (not via the kotlinVersion project property) because the
    // `plugins {}` block is resolved before the rest of the script, so it cannot see
    // properties/variables defined elsewhere in this file. Keep in sync with
    // jvm/gradle.properties' kotlinVersion.
    kotlin("plugin.serialization") version "2.2.21"
}

dependencies {
    // Reuses DnaSequence — otherwise pure Kotlin, no htsjdk/BWA/external aligner binary. Panels
    // here are targeted (short flanking contexts, not whole-genome), so a lightweight in-house
    // k-mer-anchor matcher is sufficient; see AnchorAlignmentGenotypeCaller's class doc.
    implementation(project(":pipeline"))

    // SnpPanel/locus-stats resources are plain JSON files shipped alongside the .onnx model.
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
}

// useJUnitPlatform() is configured for all modules in the root build.gradle.kts.
