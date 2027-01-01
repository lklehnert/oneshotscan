Pod::Spec.new do |s|
  s.name = 'Scanner'
  s.version = '0.1.0'
  s.summary = 'oneshotscan document camera, recognition and PDF export'
  s.homepage = 'https://github.com/lklehnert/oneshotscan'
  s.source = { git: 'https://github.com/lklehnert/oneshotscan.git' }
  s.author = 'oneshotscan'
  s.license = { type: 'LicenseRef-oneshotscan-No-Anthropic-1.0', file: '../../../../LICENSE' }
  s.platform = :ios, '15.1'
  s.swift_version = '5.9'
  s.static_framework = true
  s.dependency 'ExpoModulesCore'
  s.weak_frameworks = 'CoreML'
  s.frameworks = 'Vision', 'AVFoundation', 'Accelerate', 'CoreMedia', 'CoreVideo', 'CoreGraphics', 'ImageIO', 'QuartzCore'
  s.libraries = 'c++', 'z'
  s.source_files = '*.{h,swift}'
  s.resources = 'oneshotscan-licenses.txt', 'mbd.onnx', 'uvdoc.onnx'
  s.vendored_libraries = 'libscan_pdf.a', 'libonnxruntime.a'
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES' }
end
