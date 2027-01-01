package de.oneshotscan.scanner

import android.Manifest
import android.app.ActivityManager
import android.content.Intent
import android.graphics.Color
import android.graphics.BitmapFactory
import android.hardware.display.DisplayManager
import android.widget.ImageView
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.addCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.doOnAttach
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors

class CameraActivity : ComponentActivity() {
  companion object {
    const val PAGES = "pages"
    const val PERMISSION_DENIED = RESULT_FIRST_USER
    private const val CAMERA_ERROR = RESULT_FIRST_USER + 1
  }

  private val executor by lazy { ContextCompat.getMainExecutor(this) }
  private val folder by lazy { File(cacheDir, "scans").apply { mkdirs() } }
  private val pages = ArrayList<String>()
  private val analysisThread = Executors.newSingleThreadExecutor()
  private lateinit var provider: ProcessCameraProvider
  private val photo = ImageCapture.Builder().build()
  // Prefer a display-quality 4:3 surface independently of the disposable RGBA
  // frames. Leave other sizes available for devices with stream limits.
  private val stream = Preview.Builder()
    .setResolutionSelector(resolution(1440, 1080))
    .build()
  private val analysis = ImageAnalysis.Builder()
    .setResolutionSelector(resolution(960, 720))
    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
    .build()
  private lateinit var boundary: BoundaryView
  private lateinit var review: ImageView
  private lateinit var preview: PreviewView
  private lateinit var frame: FrameLayout
  private lateinit var controls: LinearLayout
  private var pendingPage: File? = null
  private var busy = false
  private var preparation: Job? = null
  private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
    if (allowed) preview.doOnAttach { openCamera() } else finishWith(PERMISSION_DENIED)
  }

  private fun resolution(width: Int, height: Int) = ResolutionSelector.Builder()
    .setResolutionStrategy(ResolutionStrategy(
      Size(width, height), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER
    ))
    .build()

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    val root = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      setBackgroundColor(Color.BLACK)
    }
    ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
      val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout())
      view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
      insets
    }
    frame = FrameLayout(this)
    preview = PreviewView(this).apply {
      implementationMode = PreviewView.ImplementationMode.PERFORMANCE
      scaleType = PreviewView.ScaleType.FIT_CENTER
    }
    boundary = BoundaryView(preview)
    review = ImageView(this).apply {
      scaleType = ImageView.ScaleType.FIT_CENTER
      visibility = View.GONE
    }
    frame.addView(preview)
    frame.addView(boundary)
    frame.addView(review)
    controls = LinearLayout(this).apply { gravity = Gravity.CENTER }
    root.addView(frame, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
    root.addView(controls, MATCH_PARENT, dp(88))
    setContentView(root)
    onBackPressedDispatcher.addCallback(this) {
      if (!busy) {
        if (pendingPage != null) showPreview() else finishWith(RESULT_CANCELED)
      }
    }
    permission.launch(Manifest.permission.CAMERA)
  }

  private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

  private val rotationListener = object : DisplayManager.DisplayListener {
    override fun onDisplayAdded(id: Int) {}
    override fun onDisplayRemoved(id: Int) {}
    override fun onDisplayChanged(id: Int) {
      val display = preview.display ?: return
      if (display.displayId == id && !busy && pendingPage == null && photo.targetRotation != display.rotation) {
        updateRotation()
      }
    }
  }

  // Prepare one session while framing. The scanner takes ownership on
  // capture. Release unused weights when the preview leaves the screen.
  private fun preparePage() {
    val previous = preparation
    if (previous?.isActive == true) return
    preparation = lifecycleScope.launch(Dispatchers.IO) {
      previous?.join()
      try {
        val models = DocumentImage.prepare(applicationContext)
        val manager = getSystemService(ActivityManager::class.java) ?: return@launch
        val memory = ActivityManager.MemoryInfo().also { manager.getMemoryInfo(it) }
        // Leave headroom for CameraX and the temporary ONNX weight buffers.
        val headroom = memory.availMem - memory.threshold
        if (manager.isLowRamDevice || memory.lowMemory || headroom < 512L * 1024 * 1024) return@launch
        ensureActive()
        try {
          DocumentImage.preparePage(models.path)
          awaitCancellation()
        } finally {
          DocumentImage.preparePage(null)
        }
      } catch (_: java.io.IOException) {
        // Retry asset installation at capture time.
      }
    }
  }

  private fun openCamera() {
    val future = ProcessCameraProvider.getInstance(this)
    future.addListener({
      if (!isFinishing && !isDestroyed) {
        try {
          provider = future.get()
          stream.setSurfaceProvider(preview.surfaceProvider)
          getSystemService(DisplayManager::class.java).registerDisplayListener(rotationListener, null)
          showPreview()
        } catch (_: Exception) {
          finishWith(CAMERA_ERROR)
        }
      }
    }, executor)
  }

  private fun updateRotation() {
    boundary.clear()
    val rotation = checkNotNull(preview.display).rotation
    photo.targetRotation = rotation
    stream.targetRotation = rotation
    analysis.targetRotation = rotation
    analysis.setAnalyzer(analysisThread, boundary.analyzer())
  }

  override fun onStop() {
    preparation?.cancel()
    analysis.clearAnalyzer()
    boundary.clear()
    super.onStop()
  }

  override fun onStart() {
    super.onStart()
    if (::provider.isInitialized && !busy && pendingPage == null) {
      preparePage()
      preview.doOnAttach { updateRotation() }
    }
  }

  override fun onDestroy() {
    getSystemService(DisplayManager::class.java).unregisterDisplayListener(rotationListener)
    analysis.clearAnalyzer()
    boundary.clear()
    analysisThread.shutdown()
    pendingPage?.delete()
    super.onDestroy()
  }

  private fun action(label: String, onClick: () -> Unit) {
    val button = Button(this, null, android.R.attr.borderlessButtonStyle).apply {
      text = label
      isAllCaps = false
      setTextColor(Color.WHITE)
      setOnClickListener { onClick() }
    }
    controls.addView(button, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
  }

  private fun showPreview() {
    pendingPage?.delete()
    pendingPage = null
    review.setImageDrawable(null)
    review.visibility = View.GONE
    busy = false
    try {
      updateRotation()
      // A shared ViewPort would crop the saved JPEG to the viewfinder.
      provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, stream, analysis, photo)
    } catch (_: Exception) {
      finishWith(CAMERA_ERROR)
      return
    }
    preparePage()
    controls.removeAllViews()
    action(getString(android.R.string.cancel)) { finishWith(RESULT_CANCELED) }
    val shutter = Button(this).apply {
      contentDescription = getString(R.string.scan_shutter)
      background = GradientDrawable().apply {
        shape = GradientDrawable.OVAL
        setColor(Color.WHITE)
        setStroke(dp(3), Color.GRAY)
      }
      setOnClickListener { takePhoto() }
    }
    controls.addView(shutter, dp(64), dp(64))
    if (pages.isEmpty()) controls.addView(View(this), LinearLayout.LayoutParams(0, 0, 1f))
    else action(getString(R.string.scan_done, pages.size)) { finishWith(RESULT_OK) }
  }

  private fun processing() {
    busy = true
    controls.removeAllViews()
    controls.addView(ProgressBar(this))
  }

  private fun takePhoto() {
    if (busy || pendingPage != null) return
    processing()
    boundary.clear()
    analysis.clearAnalyzer()
    val raw = File(folder, "${UUID.randomUUID()}.jpg")
    val options = ImageCapture.OutputFileOptions.Builder(raw).build()
    // The timer and CameraX callbacks run on the main thread. Only the first
    // completion owns this capture, even if unbinding triggers another callback.
    var waiting = true
    fun captureFailed() {
      raw.delete()
      if (!waiting || isDestroyed || isFinishing) return
      waiting = false
      provider.unbind(stream, analysis, photo)
      failed()
    }
    val timeout = lifecycleScope.launch {
      delay(15_000)
      captureFailed()
    }
    val callback = object : ImageCapture.OnImageSavedCallback {
      override fun onError(error: ImageCaptureException) {
        timeout.cancel()
        captureFailed()
      }

      override fun onImageSaved(result: ImageCapture.OutputFileResults) {
        timeout.cancel()
        if (!waiting || isDestroyed || isFinishing) {
          raw.delete()
          return
        }
        waiting = false
        provider.unbind(stream, analysis, photo)
        val page = File(folder, "${UUID.randomUUID()}.jpg")
        lifecycleScope.launch {
          try {
            val bitmap = withContext(Dispatchers.IO) {
              DocumentImage.process(applicationContext, raw, page)
              checkNotNull(BitmapFactory.decodeFile(page.path))
            }
            preparation?.cancel()
            pendingPage = page
            review.setImageBitmap(bitmap)
            review.visibility = View.VISIBLE
            busy = false
            controls.removeAllViews()
            action(getString(R.string.scan_retake)) { showPreview() }
            action(getString(R.string.scan_next)) { accept(more = true) }
            action(getString(R.string.scan_done, pages.size + 1)) { accept(more = false) }
          } catch (error: CancellationException) {
            throw error
          } catch (_: Exception) {
            failed()
          } finally {
            raw.delete()
            if (page != pendingPage) page.delete()
          }
        }
      }
    }
    try {
      photo.takePicture(options, executor, callback)
    } catch (_: IllegalStateException) {
      timeout.cancel()
      captureFailed()
    }
  }

  private fun accept(more: Boolean) {
    pages.add(Uri.fromFile(checkNotNull(pendingPage)).toString())
    pendingPage = null
    if (more) showPreview() else finishWith(RESULT_OK)
  }

  private fun failed() {
    Toast.makeText(this, R.string.scan_failed, Toast.LENGTH_SHORT).show()
    showPreview()
  }

  private fun finishWith(result: Int) {
    if (result == RESULT_OK) {
      setResult(result, Intent().putStringArrayListExtra(PAGES, pages))
    } else {
      pages.forEach { File(checkNotNull(Uri.parse(it).path)).delete() }
      setResult(result)
    }
    finish()
  }
}
