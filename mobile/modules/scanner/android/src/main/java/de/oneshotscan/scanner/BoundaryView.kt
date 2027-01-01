package de.oneshotscan.scanner

import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.view.View
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.view.PreviewView

internal class BoundaryView(private val preview: PreviewView) : View(preview.context) {
  private val path = Path()
  private var sensorPath: Path? = null
  private val stroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
    color = 0xff27dcad.toInt()
    style = Paint.Style.STROKE
    strokeWidth = 2 * resources.displayMetrics.density
    strokeJoin = Paint.Join.ROUND
  }
  private var generation = 0

  fun clear() {
    generation++
    sensorPath = null
    invalidate()
  }

  // Each camera binding owns its analyzer. A late frame from the previous
  // binding must never draw on a review image or a newly rotated preview.
  fun analyzer(): ImageAnalysis.Analyzer {
    val current = generation
    var nextFrame = Long.MIN_VALUE
    return ImageAnalysis.Analyzer { image ->
      try {
        val now = android.os.SystemClock.elapsedRealtime()
        if (now >= nextFrame) {
          nextFrame = now + 100
          val contour = contourInSensor(image)
          post {
            if (generation == current) {
              sensorPath = contour
              invalidate()
            }
          }
        }
      } finally {
        image.close()
      }
    }
  }

  private fun contourInSensor(image: ImageProxy): Path? {
    val toSensor = Matrix()
    if (!image.imageInfo.sensorToBufferTransformMatrix.invert(toSensor)) return null
    val plane = image.planes.first()
    val xy = DocumentImage.outline(plane.buffer, image.width, image.height, plane.rowStride,
      image.imageInfo.rotationDegrees) ?: return null
    if (xy.size < 6) return null
    for (i in xy.indices step 2) {
      xy[i] *= image.width.toFloat()
      xy[i + 1] *= image.height.toFloat()
    }
    toSensor.mapPoints(xy)
    // The closed quadratic spline meets at the midpoint of each pair of
    // samples. Construct it off the UI thread, still in sensor coordinates.
    return Path().apply {
      moveTo((xy[xy.size - 2] + xy[0]) / 2, (xy.last() + xy[1]) / 2)
      for (i in xy.indices step 2) {
        val next = (i + 2) % xy.size
        quadTo(xy[i], xy[i + 1], (xy[i] + xy[next]) / 2, (xy[i + 1] + xy[next + 1]) / 2)
      }
      close()
    }
  }

  override fun onDraw(canvas: Canvas) {
    val contour = sensorPath ?: return
    val display = preview.sensorToViewTransform ?: return
    contour.transform(display, path)
    canvas.drawPath(path, stroke)
  }
}
