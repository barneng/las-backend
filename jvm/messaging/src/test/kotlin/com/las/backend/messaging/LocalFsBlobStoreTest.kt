package com.las.backend.messaging

import org.junit.jupiter.api.io.TempDir
import java.io.ByteArrayInputStream
import java.nio.file.Files
import java.nio.file.NoSuchFileException
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LocalFsBlobStoreTest {

    @Test
    fun `put then openStream returns identical bytes`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        val bytes = "hello world".toByteArray(Charsets.UTF_8)

        store.put("a/b/key.seq", ByteArrayInputStream(bytes))

        val readBack = store.openStream("a/b/key.seq").use { it.readBytes() }
        assertContentEquals(bytes, readBack)
    }

    @Test
    fun `put overwrites an existing key`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        store.put("key", ByteArrayInputStream("first".toByteArray()))
        store.put("key", ByteArrayInputStream("second".toByteArray()))

        val readBack = store.openStream("key").use { it.readBytes() }
        assertContentEquals("second".toByteArray(), readBack)
    }

    @Test
    fun `delete removes the blob`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        store.put("key", ByteArrayInputStream("data".toByteArray()))

        store.delete("key")

        assertFalse(Files.exists(tempDir.resolve("key")))
    }

    @Test
    fun `delete of a missing key is a no-op`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        // Should not throw per Files.deleteIfExists semantics.
        store.delete("never-existed")
    }

    @Test
    fun `openStream of a missing key throws NoSuchFileException`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        assertFailsWith<NoSuchFileException> {
            store.openStream("missing")
        }
    }

    @Test
    fun `key escaping the base directory is rejected`(@TempDir tempDir: Path) {
        val store = LocalFsBlobStore(tempDir)
        assertFailsWith<IllegalArgumentException> {
            store.put("../escape.seq", ByteArrayInputStream("data".toByteArray()))
        }
    }

    @Test
    fun `constructor creates the base directory if missing`(@TempDir tempDir: Path) {
        val nested = tempDir.resolve("nested/blobs")
        assertTrue(Files.notExists(nested))

        LocalFsBlobStore(nested)

        assertTrue(Files.isDirectory(nested))
    }
}
