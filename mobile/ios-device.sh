#!/usr/bin/env bash
# Build the portable parts in Linux. Keep Xcode, signing and USB on the Mac.
set -euo pipefail

cd "$(dirname "$0")/.."
case "${1:-}" in
    ""|--prepare-only) ;;
    *) echo "Usage: $0 [--prepare-only]" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then exit 2; fi

if [[ ${1:-} != --prepare-only ]]; then
    if [[ $(uname -s) != Darwin ]]; then
        echo "Run the device build on macOS with Xcode and the iOS SDK." >&2
        exit 1
    fi
    if [[ -z ${DEVELOPER_DIR:-} && -d /Applications/Xcode.app/Contents/Developer ]] &&
       ! xcrun --sdk iphoneos --show-sdk-path >/dev/null 2>&1; then
        export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
    fi
    if ! xcrun --sdk iphoneos --show-sdk-path >/dev/null 2>&1; then
        echo "Missing iOS SDK. Install Xcode with iOS support and open it once." >&2
        exit 1
    fi
    for tool in python3 rustup npm pod; do
        if ! command -v "$tool" >/dev/null; then
            echo "Missing $tool on the Mac. See mobile/README.md." >&2
            exit 1
        fi
    done
fi

models=${ONESHOTSCAN_MODEL_DIR:-"$PWD/.build/models"}
for file in mbd.onnx uvdoc.onnx; do
    if [[ ! -s "$models/$file" ]]; then
        echo "Missing $models/$file. Run make train or set ONESHOTSCAN_MODEL_DIR." >&2
        exit 1
    fi
done
models=$(cd "$models" && pwd -P)
image=oneshotscan-ios:local
docker build --file mobile/ios.Dockerfile --tag "$image" .
mkdir -p .build
work=$(mktemp -d "$PWD/.build/ios-device.XXXXXXXX")
docker run --rm --network none --read-only --cap-drop ALL --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$models,target=/models,readonly" \
    --mount "type=bind,source=$work,target=/out" "$image"
cd "$work/mobile"
test -s ../main.jsbundle
test -s ios/oneshotscan.xcodeproj/project.pbxproj
test -s modules/scanner/ios/oneshotscan-licenses.txt
test -s pdf/target/opencv-ios/include/opencv2/core.hpp
test -s pdf/target/opencv-ios/libopencv2.a
echo "Prepared iOS project in $PWD"
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi

xcrun lipo pdf/target/opencv-ios/libopencv2.a -verify_arch arm64
export EXPO_NO_TELEMETRY=1
rustup target add aarch64-apple-ios
python3 build-scanner.py ios --ios-step native
npm ci --include=dev --no-audit --no-fund
(cd ios && pod install)
device=(--device)
if [[ -n ${IOS_DEVICE:-} ]]; then device+=("$IOS_DEVICE"); fi
./node_modules/.bin/expo run:ios --no-install --configuration Release --no-bundler "${device[@]}"
