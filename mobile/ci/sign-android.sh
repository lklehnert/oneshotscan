#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${ANDROID_KEYSTORE_BASE64:?}" "${ANDROID_STORE_PASSWORD:?}" "${ANDROID_KEY_ALIAS:?}" "${ANDROID_KEY_PASSWORD:?}"
store=$(mktemp "$RUNNER_TEMP/upload.XXXXXXXX")
trap 'rm -f "$store"' EXIT
printf '%s' "$ANDROID_KEYSTORE_BASE64" | base64 --decode > "$store"
unset ANDROID_KEYSTORE_BASE64
input=android/app/build/outputs/bundle/release/app-release.aab
python3 - "$input" <<'PY'
import hashlib, sys, zipfile

with zipfile.ZipFile(sys.argv[1]) as bundle:
    files = set(bundle.namelist())
    if any(f.startswith('META-INF/') and f.endswith(('.SF', '.RSA', '.DSA', '.EC')) for f in files):
        raise SystemExit('Unexpected signature on release bundle')
    manifest = bundle.read('base/manifest/AndroidManifest.xml')
    if b'android.permission.CAMERA' not in manifest or b'android.permission.INTERNET' in manifest:
        raise SystemExit('Expected offline camera permissions in release bundle')
    abis = {f.split('/')[2] for f in files if f.startswith('base/lib/') and f.endswith('.so')}
    if abis != {'arm64-v8a', 'x86_64'}:
        raise SystemExit(f'Unexpected Android architectures: {abis}')
    for abi in abis:
        for library in ('libscan_pdf.so', 'libonnxruntime.so', 'libopencv_java4.so', 'libc++_shared.so',
                        'libtesseract.so', 'libleptonica.so', 'libjpeg.so', 'libpngx.so'):
            bundle.getinfo(f'base/lib/{abi}/{library}')
    for asset in ('index.android.bundle', 'models/mbd.onnx', 'models/uvdoc.onnx', 'models/version',
                  'tessdata/deu.traineddata', 'tessdata/eng.traineddata'):
        if not bundle.getinfo(f'base/assets/{asset}').file_size:
            raise SystemExit(f'Empty Android asset: {asset}')
    hashes = bundle.read('base/assets/models/version').decode().split('-')
    for name, expected in zip(('mbd.onnx', 'uvdoc.onnx'), hashes, strict=True):
        with bundle.open('base/assets/models/' + name) as model:
            if hashlib.file_digest(model, 'sha256').hexdigest() != expected:
                raise SystemExit(f'Incorrect Android model: {name}')
    # Check DEX type descriptors. AndroidX also declares optional photo-picker
    # intent names as string constants, which carry no dependency on GMS.
    for path in files:
        if path.endswith(('.dex', '/AndroidManifest.xml')):
            data = bundle.read(path)
            for package in ('com.google.android.gms', 'com.google.mlkit', 'com.google.firebase'):
                prefix = 'L' + package.replace('.', '/') + '/' if path.endswith('.dex') else package + '.'
                if prefix.encode() in data:
                    raise SystemExit(f'{package} found in {path}')
PY
jarsigner -keystore "$store" -storepass:env ANDROID_STORE_PASSWORD -keypass:env ANDROID_KEY_PASSWORD \
  -signedjar oneshotscan.aab "$input" "$ANDROID_KEY_ALIAS"
jarsigner -verify -strict -keystore "$store" -storepass:env ANDROID_STORE_PASSWORD \
  oneshotscan.aab "$ANDROID_KEY_ALIAS"
