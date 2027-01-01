#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${IOS_CERTIFICATE_BASE64:?}" "${IOS_CERTIFICATE_PASSWORD:?}" "${IOS_PROFILE_BASE64:?}"
work=$(mktemp -d "$RUNNER_TEMP/ios-signing.XXXXXXXX")
keychain="$work/scan.keychain-db"
profile=''
cleanup() {
  security delete-keychain "$keychain" || true
  if [[ -n $profile ]]; then rm -f "$profile"; fi
  rm -rf "$work"
}
trap cleanup EXIT
printf '%s' "$IOS_PROFILE_BASE64" | base64 --decode > "$work/profile.mobileprovision"
unset IOS_PROFILE_BASE64
if [[ -n ${IOS_PRIVATE_KEY_PEM:-} ]]; then
  # Apple returns a DER certificate for the public key in the signing request.
  printf '%s\n' "$IOS_PRIVATE_KEY_PEM" > "$work/private.pem"
  unset IOS_PRIVATE_KEY_PEM
  printf '%s' "$IOS_CERTIFICATE_BASE64" | base64 --decode | openssl x509 -inform DER -out "$work/distribution.pem"
  openssl pkcs12 -export -in "$work/distribution.pem" -inkey "$work/private.pem" \
    -passin env:IOS_CERTIFICATE_PASSWORD -passout env:IOS_CERTIFICATE_PASSWORD \
    -keypbe PBE-SHA1-3DES -certpbe PBE-SHA1-3DES -macalg sha1 -out "$work/distribution.p12"
else
  printf '%s' "$IOS_CERTIFICATE_BASE64" | base64 --decode > "$work/distribution.p12"
fi
unset IOS_CERTIFICATE_BASE64
password=$(openssl rand -hex 32)
security create-keychain -p "$password" "$keychain"
security set-keychain-settings -lut 7200 "$keychain"
security unlock-keychain -p "$password" "$keychain"
security import "$work/distribution.p12" -k "$keychain" -P "$IOS_CERTIFICATE_PASSWORD" -T /usr/bin/codesign
unset IOS_CERTIFICATE_PASSWORD
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$password" "$keychain" >/dev/null
security list-keychains -d user -s "$keychain" "$HOME/Library/Keychains/login.keychain-db"
security cms -D -i "$work/profile.mobileprovision" > "$work/profile.plist"
team=$(/usr/libexec/PlistBuddy -c 'Print :TeamIdentifier:0' "$work/profile.plist")
uuid=$(/usr/libexec/PlistBuddy -c 'Print :UUID' "$work/profile.plist")
name=$(/usr/libexec/PlistBuddy -c 'Print :Name' "$work/profile.plist")
profiles="$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles"
mkdir -p "$profiles"
profile="$profiles/$uuid.mobileprovision"
cp "$work/profile.mobileprovision" "$profile"

identity=$(python3 - "$work" "$keychain" <<'PY'
import hashlib, pathlib, plistlib, re, subprocess, sys

work = pathlib.Path(sys.argv[1])
profile = plistlib.loads((work / 'profile.plist').read_bytes())
bundle = subprocess.check_output(['node', '-p', "require('./app.config').ios.bundleIdentifier"], text=True).strip()
app_id = profile['Entitlements']['application-identifier']
if (app_id.partition('.')[2] != bundle or profile['Entitlements'].get('get-task-allow')
        or 'ProvisionedDevices' in profile or profile.get('ProvisionsAllDevices')):
    raise SystemExit('Expected an App Store Connect profile for ' + bundle)

# Match the certificate in the profile to a valid identity with a private key.
# security find-identity identifies certificates by their SHA-1 fingerprints.
allowed = {hashlib.sha1(cert).hexdigest().upper() for cert in profile['DeveloperCertificates']}
identities = subprocess.check_output(
    ['security', 'find-identity', '-v', '-p', 'codesigning', sys.argv[2]], text=True)
for line in identities.splitlines():
    match = re.search(r'([A-Fa-f0-9]{40})\s+"((?:Apple|iPhone) Distribution: .+)"', line)
    if match and match[1].upper() in allowed:
        fingerprint, name = match.groups()
        break
else:
    raise SystemExit('The provisioning profile does not match a valid imported distribution identity')

options = {
    'method': 'app-store-connect', 'destination': 'export', 'signingStyle': 'manual',
    'signingCertificate': fingerprint, 'teamID': profile['TeamIdentifier'][0],
    'provisioningProfiles': {bundle: profile['UUID']}, 'manageAppVersionAndBuildNumber': False,
}
(work / 'ExportOptions.plist').write_bytes(plistlib.dumps(options))
print(name)
PY
)

xcodebuild -workspace ios/oneshotscan.xcworkspace -scheme oneshotscan -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$work/scan.xcarchive" \
  SCAN_TEAM="$team" SCAN_PROFILE="$name" SCAN_IDENTITY="$identity" archive
xcodebuild -exportArchive -archivePath "$work/scan.xcarchive" -exportPath "$work/export" \
  -exportOptionsPlist "$work/ExportOptions.plist"
cp "$work"/export/*.ipa oneshotscan.ipa
unzip -q oneshotscan.ipa -d "$work/check"
codesign --verify --deep --strict "$work"/check/Payload/*.app
for model in mbd uvdoc; do
  test -s "$work"/check/Payload/*.app/"$model.onnx"
done
