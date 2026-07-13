package com.las.backend.messaging

import java.io.InputStream
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.StandardCopyOption

/**
 * [BlobStore] implementation that writes blobs as plain files under [baseDir]. Designed so an
 * `S3BlobStore` can replace it later with no interface change: everything above [BlobStore]
 * (routes, [AnalysisRunner]) only ever calls [BlobStore.put]/[BlobStore.openStream]/
 * [BlobStore.delete].
 *
 * On a single host, :api and :worker must be configured with the same [baseDir] (env `BLOB_DIR`)
 * so a blob written by the API process is visible to the worker process. In the EKS deployment
 * this whole class is replaced by an S3-backed one and that constraint disappears.
 */
class LocalFsBlobStore(private val baseDir: Path = defaultBaseDir()) : BlobStore {

    init {
        Files.createDirectories(baseDir)
    }

    override fun put(key: String, input: InputStream) {
        val target = resolve(key)
        Files.createDirectories(target.parent)
        input.use { source ->
            Files.copy(source, target, StandardCopyOption.REPLACE_EXISTING)
        }
    }

    override fun openStream(key: String): InputStream = Files.newInputStream(resolve(key))

    override fun delete(key: String) {
        Files.deleteIfExists(resolve(key))
    }

    private fun resolve(key: String): Path {
        val resolved = baseDir.resolve(key).normalize()
        require(resolved.startsWith(baseDir)) { "Blob key escapes base directory: $key" }
        return resolved
    }

    companion object {
        /** `BLOB_DIR` env var if set, otherwise a fresh temp directory (single-process dev use). */
        fun defaultBaseDir(): Path {
            val configured = System.getenv("BLOB_DIR")
            return if (configured != null) Path.of(configured) else Files.createTempDirectory("las-blobs-")
        }
    }
}
