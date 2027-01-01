#!/usr/bin/env bash
# Run only on a disposable macOS runner. Never build or distribute a device IPA here.
set -euo pipefail

src="$PWD/mobile"
output="$PWD/screenshots"
work=$(mktemp -d "$RUNNER_TEMP/preview.XXXXXXXX")
mkdir "$output"
cd "$work"
cp "$src"/{app.config.js,icon.png,index.ts,package.json,package-lock.json,pages.ts,tsconfig.json} .
swift "$src/ci/store-pages.swift"

# Simulators have no rear camera. Supply the camera result and select the
# second page for the editing view, using the existing reducer and UI.
node - "$src/App.tsx" <<'NODE'
const fs = require('node:fs');
const source = fs.readFileSync(process.argv[2], 'utf8');
const camera = /const scanner = requireNativeModule<[\s\S]+?>\('Scanner'\);/;
const add = "dispatch({ type: 'add', pages: batch });";
if (!camera.test(source) || !source.includes(add)) throw Error('Check the screenshot fixtures against App.tsx');
const preview = source.replace(camera, `
  const scanner = {
    clean: async () => {},
    capture: async () => [
      require('./page-1.jpg'), require('./page-2.jpg'), require('./page-3.jpg'),
    ].map(asset => Image.resolveAssetSource(asset).uri),
  };
`).replace(add, add + `
  if (require('react-native').Settings.get('StoreScreen') === 'edit') {
    dispatch({ type: 'select', index: 1 });
    setEditing(true);
  }
`);
fs.writeFileSync('App.tsx', preview, {flag: 'wx'});
NODE

device=$(xcrun simctl list devices available --json | jq -er '
  [.devices[] | .[] | select(.name | test("^iPhone (16|17) Pro Max$"))]
  | sort_by(.name) | last.udid')
xcrun simctl boot "$device"
npm ci
npx expo prebuild --platform ios --no-install
(cd ios && pod install)
xcodebuild -quiet -workspace ios/oneshotscan.xcworkspace -scheme oneshotscan \
  -configuration Release -destination "platform=iOS Simulator,id=$device" \
  -derivedDataPath "$RUNNER_TEMP/DerivedData" CODE_SIGNING_ALLOWED=NO ONLY_ACTIVE_ARCH=YES build
xcrun simctl bootstatus "$device" -b
xcrun simctl install "$device" "$RUNNER_TEMP/DerivedData/Build/Products/Release-iphonesimulator/oneshotscan.app"
xcrun simctl status_bar "$device" override --time '9:41' --batteryState charged --batteryLevel 100
for view in review edit; do
  xcrun simctl launch "$device" de.oneshotscan.app -StoreScreen "$view" -AppleLanguages '(en)' -AppleLocale en_US
  sleep 7
  xcrun simctl io "$device" screenshot "$output/$view.png"
  xcrun simctl terminate "$device" de.oneshotscan.app
done
