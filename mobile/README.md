# oneshotscan for Android and iPhone

## Scan several pages

1. Open the app and allow camera access. Fit the whole sheet in the frame
   and take a photo. You can use the shutter even if the outline is missing.
2. Check the corrected page. Tap **Retake** to replace it, **+ Page** to
   photograph another sheet or **Done** to review the document.
3. Tap a thumbnail and choose **Edit**. Use **Earlier**, **Later** or
   **Delete**, then tap **Done**.
4. Save the PDF. On Android, tap **Save PDF**. On iPhone, tap **Share PDF**
   and choose **Save to Files**. On either platform, **Share PDF** lets
   you send the file to another app.

Save a copy before tapping **New**. This discards the current pages and
reopens the camera. If an export fails, retry from the review screen.

[Help](../SUPPORT.md) · [iPhone privacy](../PRIVACY.md) · [Device builds](#run-on-a-phone) ·
[Signing](#signed-builds) · [How scanning works](#processing-and-storage)

## Run on a phone

Use Node.js 22.x (22.16 or later), npm, stable Rust with rustup, Python 3.12+,
curl and libclang. Run [`make train`](../tools/training.md) at the repository
root or set `ONESHOTSCAN_MODEL_DIR` to an absolute directory containing
`mbd.onnx` and `uvdoc.onnx`. The build checks `training.json` if present.

Run the following and the platform commands from `mobile/`.

```sh
npm ci
npm run check
cargo test --locked --manifest-path pdf/Cargo.toml
```

### Android

Use JDK 17 and set `ANDROID_HOME` to your SDK. To override the NDK path,
set `ANDROID_NDK_HOME`. Connect an ARM64 or x86-64 device with a rear camera.
AOSP works without Google Play services or microG.

```sh
sdkmanager 'platforms;android-36' 'build-tools;35.0.0' 'build-tools;36.0.0' 'ndk;27.1.12297006' 'cmake;3.22.1' 'platform-tools'
rustup target add aarch64-linux-android x86_64-linux-android
npm run android
```

The first build downloads and verifies language files, license notices,
pnnx and ncnn. [android_vulkan.py](android_vulkan.py) converts UVDoc locally
for ARM64. When updating the models or ncnn, update the model directory
version to match all four files and the ncnn release.

Debug builds use Metro over the network. The release includes the models
and JavaScript and omits the internet permission.

### iPhone

Use a Mac with Xcode, the iOS SDK, CocoaPods and an Apple development team.
Pair a physical iPhone and enable Developer Mode. The Rust library targets
ARM64 devices.

```sh
rustup target add aarch64-apple-ios
npm run ios
```

Both platform commands run [build-scanner.py](build-scanner.py) to compile
the scanner and PDF writer and package the models. The build uses pinned
OpenCV binaries and the ONNX Runtime C API. iOS links the static ARM64
library from the verified Microsoft.ML.OnnxRuntime package.

Expo generates `android/` and `ios/`. Edit [modules/scanner](modules/scanner)
and [app.config.js](app.config.js). After configuration changes, build the
native library for your platform and run `npx expo prebuild --clean` to
regenerate the projects. This replaces local edits in the generated folders.

## Prepare the iOS app with Docker

With Docker BuildKit and the models above, run this from the repository root.

```sh
bash mobile/ios-device.sh --prepare-only
```

The image `oneshotscan-ios:local` runs app and PDF tests, checks the PDF
crate for ARM64 iOS, extracts OpenCV and generates the Xcode project,
JavaScript bundle and notices. A second container mounts the models
read-only and packages them offline. The script prints the project path
under `.build/ios-device.*`.

To install, sign in to Xcode on the Mac and configure an Apple Development
identity. Run `bash mobile/ios-device.sh` without the flag. The Mac installs
npm dependencies, builds the native scanner, signs the Release build and
installs it. Set `IOS_DEVICE` to a device name or UDID to skip the prompt.
Signing and USB access stay on the Mac.

## Signed builds

[Signed mobile apps](../.github/workflows/mobile.yml) runs as part of each
[release](../tools/releases.md). It publishes `oneshotscan-android-<tag>.aab`
and `oneshotscan-ios-<tag>.ipa` with SHA-256 files through the release workflow.
A manual run on `master` or `deploy` keeps the app packages in Actions for
seven days. [TestFlight and App Review](ci/app-store.md) require a separate run.

Both platforms use `de.oneshotscan.app`. Set `ios.version` in
[app.config.js](app.config.js) to match the App Store Connect draft.
Android reads [package.json](package.json). Releases use the commit time
in seconds since 2020-01-01 UTC as the build number. Manual builds use
`GITHUB_RUN_NUMBER`.

### Signing secrets

Set these repository Actions secrets. Keep keys outside the checkout.
Encode binary files with a command such as `openssl base64 -A -in upload.jks`.

| Secret | Value |
| --- | --- |
| `ANDROID_KEYSTORE_BASE64` | Upload keystore, JKS or PKCS#12, base64 encoded |
| `ANDROID_STORE_PASSWORD` | Keystore password |
| `ANDROID_KEY_ALIAS` | Alias of the upload key |
| `ANDROID_KEY_PASSWORD` | Private key password |
| `IOS_CERTIFICATE_BASE64` | Base64-encoded Apple Distribution or iPhone Distribution `.cer` with a separate key, or a complete base64-encoded `.p12` |
| `IOS_CERTIFICATE_PASSWORD` | Password for the encrypted private key or the `.p12` |
| `IOS_PRIVATE_KEY_PEM` | For `.cer` only, the matching encrypted PKCS#8 private key as PEM text including the header and footer. Omit for `.p12` |
| `IOS_PROFILE_BASE64` | Base64-encoded App Store Connect `.mobileprovision` matching the certificate and bundle ID |

Android signs the unsigned bundle with `jarsigner` and verifies the alias.
The iOS job reads the team from the profile, creates a temporary `.p12`
for a `.cer` and checks the identity against the profile in a temporary
keychain. It verifies the signature after exporting the IPA.

### Check the Android release

1. Install a release on AOSP. Enable airplane mode before the first launch.
2. Grant camera access. Move and rotate a bent sheet and check the outline.
3. Capture portrait and landscape pages with different headings. Try
   **Retake**, cancel a third capture, add a page, reorder it and delete it.
4. Save or share the PDF. Check page order, search for both headings and
   select text to verify its position.
5. Start a new scan. Check that the old pages are gone.

## Processing and storage

**Preview.** CameraX requests a 1440 × 1080 preview and a separate 960 × 720
analysis stream where available. iOS uses AVFoundation. A worker checks the
latest frame up to ten times per second and draws the page outline.

**Capture.** The Rust scanner reads the full JPEG and its EXIF orientation.
MBD and UVDoc locate the sheet again, so the final crop can differ from the
preview. The scanner straightens the page and corrects lighting and borders.
The app removes the temporary camera JPEG even if processing fails.

**Text recognition.** Android bundles German and English Tesseract models.
On iOS 16 and later Apple Vision detects the language. Older versions use
German and English. Recognition runs on the device, one page at a time
during export. The [PDF writer](../src/pdf/document.rs) embeds each corrected
JPEG once at 300 dpi and places text at the detected word positions.

**Cache.** The app removes temporary page images when you discard a scan
and on a fresh launch. At startup it also removes cached PDFs older than
24 hours. Saved or shared copies remain at the chosen destination.

### Android acceleration

- ARM64 devices can run the four UVDoc views with ncnn on Vulkan. The GPU
  uses FP32 arithmetic and FP16 storage when it supports both FP16 storage
  and packing. Otherwise it stores FP32. Each mode has a separate cache,
  so the first scan in a mode can take longer.
- Vulkan setup overlaps CPU page detection. The GPU can evaluate a second
  crop while the CPU refines the outline. Both checks use the refined outline.
  If Vulkan is unavailable, inference fails or the grid contains non-finite
  coordinates, the scanner retries with ONNX Runtime on the CPU. Resolution
  stays the same. x86-64 uses ONNX Runtime for both networks.
- When memory permits, the preview prepares one MBD session for the next
  shot. ARM64 uses XNNPACK with FP32 weights. Stopping the camera releases
  an unused session. Cold scans and retries use the default CPU provider.
  Text and lighting work is split by row. Android uses up to five threads
  per CPU operation.
