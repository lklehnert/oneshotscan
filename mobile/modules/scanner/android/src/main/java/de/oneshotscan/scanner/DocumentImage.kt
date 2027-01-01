package de.oneshotscan.scanner

import android.content.Context
import java.io.File
import java.nio.ByteBuffer

internal object DocumentImage {
  init { System.loadLibrary("scan_pdf") }

  external fun outline(rgba: ByteBuffer, width: Int, height: Int, stride: Int, rotation: Int): FloatArray?
  external fun preparePage(models: String?)
  private external fun scan(photo: String, page: String, models: String): Boolean

  @Synchronized
  fun prepare(context: Context): File {
    val assets = context.assets
    val version = assets.open("models/version").bufferedReader().use { it.readText().trim() }
    val root = File(context.noBackupFilesDir, "models")
    val models = File(root, version).apply { mkdirs() }
    for (name in listOf("mbd.onnx", "uvdoc.onnx", "uvdoc.ncnn.param", "uvdoc.ncnn.bin")) {
      val file = File(models, name)
      if (file.isFile) continue
      val staging = File.createTempFile(name, ".part", models)
      try {
        assets.open("models/$name").use { input ->
          staging.outputStream().use { input.copyTo(it) }
        }
        if (!staging.renameTo(file)) throw java.io.IOException("Cannot install $name")
      } finally {
        staging.delete()
      }
    }
    root.listFiles()?.filter { it != models }?.forEach { it.deleteRecursively() }
    return models
  }

  fun process(context: Context, photo: File, page: File) {
    check(scan(photo.path, page.path, prepare(context).path))
  }
}
