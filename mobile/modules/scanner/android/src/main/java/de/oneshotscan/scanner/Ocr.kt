package de.oneshotscan.scanner

import android.content.Context
import android.graphics.BitmapFactory
import com.googlecode.tesseract.android.TessBaseAPI
import com.googlecode.tesseract.android.TessBaseAPI.PageIteratorLevel.RIL_WORD
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

// Tesseract opens files by path. Publish only complete copies, including after an app update.
private fun prepareLanguages(context: Context): File {
  val root = context.cacheDir
  val directory = File(root, "tessdata").apply { mkdirs() }
  val installed = File(context.applicationInfo.sourceDir).lastModified()
  for (language in listOf("deu", "eng")) {
    val file = File(directory, "$language.traineddata")
    if (file.isFile && file.lastModified() >= installed) continue
    val temp = File.createTempFile(language, ".part", directory)
    try {
      context.assets.open("tessdata/${file.name}").use { input ->
        temp.outputStream().use { input.copyTo(it) }
      }
      check(temp.renameTo(file))
    } finally {
      temp.delete()
    }
  }
  return root
}

internal fun recognizePages(context: Context, files: List<File>): JSONArray {
  val root = prepareLanguages(context)
  val engine = TessBaseAPI()
  try {
    check(engine.init(root.path, "deu+eng", TessBaseAPI.OEM_LSTM_ONLY))
    engine.pageSegMode = TessBaseAPI.PageSegMode.PSM_AUTO
    val pages = JSONArray()
    for (file in files) {
      val bitmap = checkNotNull(BitmapFactory.decodeFile(file.path))
      try {
        engine.setImage(bitmap)
        val words = engine.words(bitmap.width, bitmap.height)
        pages.put(JSONObject().put("name", file.name).put("words", words)
          .put("width", bitmap.width).put("height", bitmap.height))
      } finally {
        bitmap.recycle()
        engine.clear()
      }
    }
    return pages
  } finally {
    engine.recycle()
  }
}

private fun TessBaseAPI.words(width: Int, height: Int): JSONArray {
  val words = JSONArray()
  // Recognition must run before obtaining the iterator. A blank page is still a valid scan.
  if (getUTF8Text().isNullOrBlank()) return words
  val iterator = resultIterator ?: return words
  try {
    iterator.begin()
    do {
      val text = iterator.getUTF8Text(RIL_WORD)?.trim().orEmpty()
      if (text.isEmpty()) continue
      val box = iterator.getBoundingRect(RIL_WORD)
      if (box.isEmpty || !box.intersect(0, 0, width, height)) continue
      val bounds = JSONArray(listOf(box.left, box.top, box.width(), box.height()))
      words.put(JSONObject().put("text", text).put("bounds", bounds))
    } while (iterator.next(RIL_WORD))
  } finally {
    iterator.delete()
  }
  return words
}
