import AVFoundation
import UIKit

// A still capture and a stream of disposable preview frames share the same lens.
final class CameraController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate,
                              AVCapturePhotoCaptureDelegate {
  private let directory: URL
  private let completion: (Result<[URL], Error>) -> Void
  private let session = AVCaptureSession()
  private let photos = AVCapturePhotoOutput()
  private let video = AVCaptureVideoDataOutput()
  private let work = DispatchQueue(label: "de.oneshotscan.camera", qos: .userInitiated)
  private let analysis = DispatchQueue(label: "de.oneshotscan.boundary", qos: .userInitiated)
  private let viewport = UIView()
  private lazy var preview = AVCaptureVideoPreviewLayer(session: session)
  private let outline = CAShapeLayer()
  private let review = UIImageView()
  private let controls = UIStackView()
  private let spinner = UIActivityIndicatorView(style: .large)
  private let german = Locale.preferredLanguages.first?.hasPrefix("de") == true
  private var pages: [URL] = []
  private var pendingPage: URL?
  private var live = false
  private var orientation = AVCaptureVideoOrientation.portrait

  // Only the analysis queue touches frame timing and detector rotation.
  private var nextFrame = 0.0
  private var previewRotation: Int32 = 90
  // The camera queue owns the still until the final photo callback.
  private var captured: Data?

  init(directory: URL, completion: @escaping (Result<[URL], Error>) -> Void) {
    self.directory = directory
    self.completion = completion
    super.init(nibName: nil, bundle: nil)
  }

  @available(*, unavailable)
  required init?(coder: NSCoder) { fatalError() }

  override var preferredStatusBarStyle: UIStatusBarStyle { .lightContent }

  override func viewDidLoad() {
    super.viewDidLoad()
    view.backgroundColor = .black
    preview.videoGravity = .resizeAspect
    viewport.layer.addSublayer(preview)
    outline.strokeColor = UIColor(red: 0.15, green: 0.86, blue: 0.68, alpha: 1).cgColor
    outline.fillColor = nil
    outline.lineWidth = 2
    outline.lineJoin = .round
    outline.actions = ["path": NSNull()]
    viewport.layer.addSublayer(outline)
    review.contentMode = .scaleAspectFit
    review.backgroundColor = .black
    review.isHidden = true
    viewport.addSubview(review)
    controls.distribution = .fillEqually
    controls.alignment = .center
    spinner.color = .white
    for child in [viewport, controls, spinner] {
      child.translatesAutoresizingMaskIntoConstraints = false
      view.addSubview(child)
    }
    let guide = view.safeAreaLayoutGuide
    NSLayoutConstraint.activate([
      viewport.topAnchor.constraint(equalTo: guide.topAnchor),
      viewport.leadingAnchor.constraint(equalTo: guide.leadingAnchor),
      viewport.trailingAnchor.constraint(equalTo: guide.trailingAnchor),
      viewport.bottomAnchor.constraint(equalTo: controls.topAnchor),
      controls.leadingAnchor.constraint(equalTo: guide.leadingAnchor),
      controls.trailingAnchor.constraint(equalTo: guide.trailingAnchor),
      controls.bottomAnchor.constraint(equalTo: guide.bottomAnchor),
      controls.heightAnchor.constraint(equalToConstant: 88),
      spinner.centerXAnchor.constraint(equalTo: controls.centerXAnchor),
      spinner.centerYAnchor.constraint(equalTo: controls.centerYAnchor)
    ])
    spinner.startAnimating()
    work.async { self.configure() }
  }

  override func viewDidLayoutSubviews() {
    super.viewDidLayoutSubviews()
    if outline.bounds.size != viewport.bounds.size { outline.path = nil }
    outline.contentsScale = view.traitCollection.displayScale
    preview.frame = viewport.bounds
    outline.frame = viewport.bounds
    review.frame = viewport.bounds
    let current: AVCaptureVideoOrientation
    switch view.window?.windowScene?.interfaceOrientation {
    case .landscapeLeft: current = .landscapeLeft
    case .landscapeRight: current = .landscapeRight
    case .portraitUpsideDown: current = .portraitUpsideDown
    default: current = .portrait
    }
    if current != orientation || preview.connection?.videoOrientation != current {
      orientation = current
      preview.connection?.videoOrientation = current
      outline.path = nil
      analysis.async { self.previewRotation = Self.rotation(current) }
    }
  }

  private static func rotation(_ orientation: AVCaptureVideoOrientation) -> Int32 {
    switch orientation {
    case .landscapeRight: return 0
    case .landscapeLeft: return 180
    case .portraitUpsideDown: return 270
    default: return 90
    }
  }

  private func configure() {
    guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
          let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input) else {
      DispatchQueue.main.async { self.finish(.failure(ScanError.unavailable)) }
      return
    }
    session.sessionPreset = .photo
    session.addInput(input)
    guard session.canAddOutput(photos) else {
      DispatchQueue.main.async { self.finish(.failure(ScanError.unavailable)) }
      return
    }
    session.addOutput(photos)
    video.alwaysDiscardsLateVideoFrames = true
    video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
    if session.canAddOutput(video) {
      session.addOutput(video)
      // layerPointConverted expects normalized points in the unrotated rear camera.
      video.connection(with: .video)?.videoOrientation = .landscapeRight
    }
    DispatchQueue.main.async { self.showCamera() }
  }

  private func button(_ title: String, _ selector: Selector) -> UIButton {
    let button = UIButton(type: .system)
    button.setTitle(title, for: .normal)
    button.tintColor = .white
    button.titleLabel?.adjustsFontSizeToFitWidth = true
    button.addTarget(self, action: selector, for: .touchUpInside)
    return button
  }

  private func show(_ actions: [UIView]) {
    controls.arrangedSubviews.forEach { $0.removeFromSuperview() }
    actions.forEach { controls.addArrangedSubview($0) }
    if actions.isEmpty { spinner.startAnimating() } else { spinner.stopAnimating() }
  }

  private func done(_ count: Int) -> UIButton {
    button((german ? "Fertig" : "Done") + " (\(count))", #selector(complete))
  }

  @objc private func showPrivacy() {
    openPrivacyPolicy()
  }

  @objc private func showCamera() {
    if let file = pendingPage { try? FileManager.default.removeItem(at: file) }
    pendingPage = nil
    review.isHidden = true
    review.image = nil
    show([])
    preview.connection?.videoOrientation = orientation
    work.async {
      self.video.setSampleBufferDelegate(self, queue: self.analysis)
      self.session.startRunning()
      let running = self.session.isRunning
      DispatchQueue.main.async {
        guard running else {
          self.finish(.failure(ScanError.unavailable))
          return
        }
        self.live = true
        let shutter = self.button("", #selector(self.takePhoto))
        let icon = UIImage(systemName: "circle.inset.filled", withConfiguration: UIImage.SymbolConfiguration(pointSize: 56))
        shutter.setImage(icon, for: .normal)
        shutter.accessibilityLabel = self.german ? "Foto aufnehmen" : "Take photo"
        let cancel = self.button(self.german ? "Abbrechen" : "Cancel", #selector(self.cancel))
        let next = self.pages.isEmpty
          ? self.button(self.german ? "Datenschutz" : "Privacy", #selector(self.showPrivacy))
          : self.done(self.pages.count)
        self.show([cancel, shutter, next])
      }
    }
  }

  func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
    let now = ProcessInfo.processInfo.systemUptime
    guard now >= nextFrame, let buffer = CMSampleBufferGetImageBuffer(sample),
          CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return }
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    nextFrame = now + 0.1
    guard let pixels = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else { return }
    let rotation = previewRotation
    var xy = [Float](repeating: 0, count: 4096)
    let count = xy.withUnsafeMutableBufferPointer { points in
      scan_outline(pixels, CVPixelBufferGetWidth(buffer), CVPixelBufferGetHeight(buffer),
                   CVPixelBufferGetBytesPerRow(buffer), rotation, points.baseAddress!, points.count)
    }
    let path = Self.contour(xy, count: count)
    DispatchQueue.main.async {
      guard self.live, rotation == Self.rotation(self.orientation) else { return }
      guard let path else { self.outline.path = nil; return }
      // Project the whole vector path with the preview's current rotation and
      // letterboxing. Only three device-to-layer conversions run on the UI thread.
      let origin = self.preview.layerPointConverted(fromCaptureDevicePoint: .zero)
      let x = self.preview.layerPointConverted(fromCaptureDevicePoint: CGPoint(x: 1, y: 0))
      let y = self.preview.layerPointConverted(fromCaptureDevicePoint: CGPoint(x: 0, y: 1))
      var transform = CGAffineTransform(a: x.x - origin.x, b: x.y - origin.y,
                                        c: y.x - origin.x, d: y.y - origin.y,
                                        tx: origin.x, ty: origin.y)
      self.outline.path = path.copy(using: &transform)
    }
  }

  private static func contour(_ xy: [Float], count: Int) -> CGPath? {
    guard count >= 6 else { return nil }
    func midpoint(_ i: Int, _ j: Int) -> CGPoint {
      CGPoint(x: CGFloat(xy[i] + xy[j]) / 2, y: CGFloat(xy[i + 1] + xy[j + 1]) / 2)
    }
    let path = CGMutablePath()
    path.move(to: midpoint(count - 2, 0))
    for i in stride(from: 0, to: count, by: 2) {
      let control = CGPoint(x: CGFloat(xy[i]), y: CGFloat(xy[i + 1]))
      path.addQuadCurve(to: midpoint(i, (i + 2) % count), control: control)
    }
    path.closeSubpath()
    return path
  }

  @objc private func takePhoto() {
    guard live else { return }
    live = false
    outline.path = nil
    show([])
    let rotation = orientation
    work.async {
      self.video.setSampleBufferDelegate(nil, queue: nil)
      self.photos.connection(with: .video)?.videoOrientation = rotation
      let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
      self.photos.capturePhoto(with: settings, delegate: self)
    }
  }

  func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
    let bytes = error == nil ? photo.fileDataRepresentation() : nil
    work.async { self.captured = bytes }
  }

  func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor settings: AVCaptureResolvedPhotoSettings, error: Error?) {
    work.async {
      self.session.stopRunning()
      defer { self.captured = nil }
      let page = self.directory.appendingPathComponent(UUID().uuidString + ".jpg")
      do {
        guard error == nil, let photo = self.captured else { throw ScanError.invalidPage }
        let original = self.directory.appendingPathComponent(UUID().uuidString + ".jpg")
        defer { try? FileManager.default.removeItem(at: original) }
        try photo.write(to: original, options: .atomic)
        guard let models = Bundle.main.resourcePath, scan_page_jpeg(original.path, page.path, models),
              let image = UIImage(contentsOfFile: page.path) else { throw ScanError.invalidPage }
        DispatchQueue.main.async {
          self.pendingPage = page
          self.review.image = image
          self.review.isHidden = false
          let retake = self.button(self.german ? "Wiederholen" : "Retake", #selector(self.showCamera))
          let more = self.button(self.german ? "+ Seite" : "+ Page", #selector(self.addPage))
          self.show([retake, more, self.done(self.pages.count + 1)])
        }
      } catch {
        try? FileManager.default.removeItem(at: page)
        DispatchQueue.main.async {
          let message = self.german ? "Scan fehlgeschlagen" : "Scan failed"
          let alert = UIAlertController(title: message, message: nil, preferredStyle: .alert)
          alert.addAction(UIAlertAction(title: "OK", style: .default) { _ in self.showCamera() })
          self.present(alert, animated: true)
        }
      }
    }
  }

  @objc private func addPage() {
    guard let file = pendingPage else { return }
    pages.append(file)
    pendingPage = nil
    showCamera()
  }

  @objc private func complete() {
    if let file = pendingPage { pages.append(file) }
    finish(.success(pages))
  }

  @objc private func cancel() {
    for file in pages { try? FileManager.default.removeItem(at: file) }
    finish(.success([]))
  }

  private func finish(_ result: Result<[URL], Error>) {
    live = false
    controls.isUserInteractionEnabled = false
    work.async {
      self.video.setSampleBufferDelegate(nil, queue: nil)
      self.session.stopRunning()
    }
    dismiss(animated: false) { self.completion(result) }
  }
}
