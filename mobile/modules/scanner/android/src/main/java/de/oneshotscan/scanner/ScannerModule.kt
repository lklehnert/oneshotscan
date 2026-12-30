package de.oneshotscan.scanner

import android.app.Activity
import android.content.Intent
import android.net.Uri
import expo.modules.kotlin.Promise
import expo.modules.kotlin.functions.Queues
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.File
import java.util.UUID

class ScannerModule : Module() {
  companion object {
    private const val CAPTURE = 8102
    private const val SAVE = 8103
    init { System.loadLibrary("scan_pdf") }
  }

  private external fun writePdf(manifest: String): Boolean
  private val context get() = checkNotNull(appContext.reactContext)
  private val folder get() = File(context.cacheDir, "scans").apply { mkdirs() }
  private var pending: Promise? = null
  private var saving: File? = null

  override fun definition() = ModuleDefinition {
    Name("Scanner")

    AsyncFunction("capture") { promise: Promise ->
      check(pending == null)
      val activity = appContext.throwingActivity
      activity.startActivityForResult(Intent(activity, CameraActivity::class.java), CAPTURE)
      pending = promise
    }.runOnQueue(Queues.MAIN)

    AsyncFunction("save") { uri: String, promise: Promise ->
      check(pending == null)
      val pdf = local(uri, "pdf")
      val intent = Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
        addCategory(Intent.CATEGORY_OPENABLE)
        type = "application/pdf"
        putExtra(Intent.EXTRA_TITLE, "scan.pdf")
      }
      appContext.throwingActivity.startActivityForResult(intent, SAVE)
      saving = pdf
      pending = promise
    }.runOnQueue(Queues.MAIN)

    OnActivityResult { _, (request, result, data) ->
      if (request != CAPTURE && request != SAVE) return@OnActivityResult
      val promise = pending ?: return@OnActivityResult
      val pdf = saving
      saving = null
      pending = null
      appContext.backgroundCoroutineScope.launch {
        try {
          if (result == Activity.RESULT_CANCELED) {
            promise.resolve(if (request == CAPTURE) emptyList<String>() else false)
          } else if (result == CameraActivity.PERMISSION_DENIED) {
            promise.reject("PERMISSION", "Camera access denied", null)
          } else if (result != Activity.RESULT_OK) {
            promise.reject("RESULT", "Scan or save failed", null)
          } else if (request == SAVE) {
            val uri = checkNotNull(data?.data)
            checkNotNull(context.contentResolver.openOutputStream(uri, "w")).use { out ->
              checkNotNull(pdf).inputStream().use { it.copyTo(out) }
            }
            promise.resolve(true)
          } else {
            val pages = data?.getStringArrayListExtra(CameraActivity.PAGES)
            check(!pages.isNullOrEmpty())
            promise.resolve(pages)
          }
        } catch (error: Exception) {
          promise.reject("DOCUMENT", "Could not read or write document", error)
        }
      }
    }

    AsyncFunction("exportPdf") { uris: List<String> ->
      val pages = recognizePages(context, uris.map { local(it, "jpg") })
      val output = File(folder, "scan-${UUID.randomUUID()}.pdf")
      val manifest = JSONObject().put("folder", folder.path).put("output", output.name).put("pages", pages)
      check(writePdf(manifest.toString()))
      Uri.fromFile(output).toString()
    }

    AsyncFunction("discard") { uris: List<String> ->
      uris.forEach { local(it, "jpg").delete() }
    }

    AsyncFunction("clean") {
      // A share target may still be reading a previous PDF when the camera reopens.
      folder.listFiles()?.forEach {
        if (it.extension == "jpg" || System.currentTimeMillis() - it.lastModified() > 86_400_000L) it.delete()
      }
      Unit
    }
  }

  private fun local(uri: String, extension: String): File {
    val file = File(checkNotNull(Uri.parse(uri).path)).canonicalFile
    require(file.parentFile == folder.canonicalFile && file.extension == extension)
    return file
  }
}
