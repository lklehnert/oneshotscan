import AVFoundation
import ExpoModulesCore
import UIKit
import Vision

enum ScanError: Error {
  case unavailable, invalidPage, writeFailed
}

func openPrivacyPolicy() {
  let url = URL(string: "https://github.com/lklehnert/oneshotscan/blob/master/PRIVACY.md")!
  UIApplication.shared.open(url)
}

func scanFolder() throws -> URL {
  let cache = try FileManager.default.url(for: .cachesDirectory, in: .userDomainMask,
                                          appropriateFor: nil, create: true)
  let folder = cache.appendingPathComponent("scans", isDirectory: true)
  try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  return folder
}

private func localPage(_ uri: String) throws -> URL {
  let folder = try scanFolder()
  guard let file = URL(string: uri), file.isFileURL, file.pathExtension == "jpg",
        file.deletingLastPathComponent().resolvingSymlinksInPath().path == folder.resolvingSymlinksInPath().path
  else { throw ScanError.invalidPage }
  return file
}

public final class ScannerModule: Module {
  private var capturing = false

  public func definition() -> ModuleDefinition {
    Name("Scanner")

    AsyncFunction("openPrivacy") {
      openPrivacyPolicy()
    }.runOnQueue(.main)

    AsyncFunction("capture") { (promise: Promise) in
      guard !self.capturing else { throw ScanError.unavailable }
      self.capturing = true
      AVCaptureDevice.requestAccess(for: .video) { granted in
        DispatchQueue.main.async {
          guard granted else {
            self.capturing = false
            promise.reject("PERMISSION", "Camera access denied")
            return
          }
          guard let host = self.appContext?.utilities?.currentViewController(),
                host.view.window != nil, let directory = try? scanFolder() else {
            self.capturing = false
            promise.reject(ScanError.unavailable)
            return
          }
          let controller = CameraController(directory: directory) { result in
            self.capturing = false
            switch result {
            case .success(let pages): promise.resolve(pages.map(\.absoluteString))
            case .failure(let error): promise.reject(error)
            }
          }
          controller.modalPresentationStyle = .fullScreen
          host.present(controller, animated: false)
        }
      }
    }.runOnQueue(.main)

    AsyncFunction("exportPdf") { (uris: [String]) -> String in
      let folder = try scanFolder()
      let output = folder.appendingPathComponent("scan-\(UUID().uuidString).pdf")
      let pages = try uris.map { uri in
        try autoreleasepool { try recognize(localPage(uri)) }
      }
      let manifest: [String: Any] = ["folder": folder.path, "output": output.lastPathComponent, "pages": pages]
      let data = try JSONSerialization.data(withJSONObject: manifest)
      guard String(decoding: data, as: UTF8.self).withCString({ scan_pdf($0) }) else {
        throw ScanError.writeFailed
      }
      return output.absoluteString
    }

    AsyncFunction("discard") { (uris: [String]) in
      for uri in uris { try? FileManager.default.removeItem(at: localPage(uri)) }
    }

    AsyncFunction("clean") {
      let folder = try scanFolder()
      let files = try FileManager.default.contentsOfDirectory(at: folder,
        includingPropertiesForKeys: [.contentModificationDateKey])
      for file in files {
        let date = try file.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        if file.pathExtension == "jpg" || (date ?? .distantPast).timeIntervalSinceNow < -86400 {
          try? FileManager.default.removeItem(at: file)
        }
      }
    }
  }
}

private func recognize(_ file: URL) throws -> [String: Any] {
  guard let image = UIImage(contentsOfFile: file.path)?.cgImage else { throw ScanError.invalidPage }
  let request = VNRecognizeTextRequest()
  request.recognitionLevel = .accurate
  if #available(iOS 16, *) {
    request.automaticallyDetectsLanguage = true
  } else {
    request.recognitionLanguages = ["de-DE", "en-US"]
  }
  try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
  let width = CGFloat(image.width)
  let height = CGFloat(image.height)
  var words: [[String: Any]] = []
  for observation in request.results ?? [] {
    guard let line = observation.topCandidates(1).first else { continue }
    guard let lineBox = word(line.string, observation.boundingBox, width, height) else { continue }
    let text = line.string
    var tokens: [[String: Any]] = []
    for token in text.split(whereSeparator: { $0.isWhitespace }) {
      let range = token.startIndex..<token.endIndex
      guard let rect = try? line.boundingBox(for: range),
            let tokenBox = word(String(token), rect.boundingBox, width, height) else {
        tokens = [lineBox]
        break
      }
      tokens.append(tokenBox)
    }
    words.append(contentsOf: tokens)
  }
  return ["name": file.lastPathComponent, "width": image.width, "height": image.height, "words": words]
}

private func word(_ text: String, _ normalized: CGRect, _ width: CGFloat, _ height: CGFloat) -> [String: Any]? {
  let box = normalized.intersection(CGRect(x: 0, y: 0, width: 1, height: 1))
  guard !box.isEmpty else { return nil }
  return ["text": text, "bounds": [box.minX * width, (1 - box.maxY) * height, box.width * width, box.height * height]]
}
