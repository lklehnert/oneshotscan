"""Package the shared Rust scanner, native runtimes and offline models for Expo."""
import argparse
import io
import os
from pathlib import Path
import platform
import shutil
import sys
import zipfile

MOBILE = Path(__file__).resolve().parent
sys.path.insert(0, str(MOBILE.parent / 'tools'))
from native import fetch, output, run
from release import verify_models

import android_vulkan

MODULE = MOBILE / 'modules/scanner'
BUILD = MOBILE / 'pdf/target'
DOWNLOADS = BUILD / 'downloads'


def native_notices(platform_name):
    runtime = '1.22.0' if platform_name == 'ios' else '1.23.2'
    ort = f'microsoft/onnxruntime/v{runtime}'
    cv = 'opencv/opencv/4.13.0'
    for name, source, digest in [
        ('OpenCV', f'{cv}/LICENSE', 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),
        ('libjpeg-turbo', f'{cv}/3rdparty/libjpeg-turbo/LICENSE.md', '96f5b328adbb78eeaaec6980d73fd558cb1e4d62560ed615646bc3cf5e532430'),
        ('libjpeg-IJG', f'{cv}/3rdparty/libjpeg-turbo/README.ijg', '75815e3bf6484201a3c3d17a1bbf10f2e8e3237f84df10a2357ea896db2a81d6'),
        ('libpng', f'{cv}/3rdparty/libpng/LICENSE', '16d9daaafbf63a31a5bdc91d4600972548fef5aaa1244202393288dbd079c49a'),
        ('zlib', f'{cv}/3rdparty/zlib/LICENSE', '845efc77857d485d91fb3e0b884aaa929368c717ae8186b66fe1ed2495753243'),
        ('ONNX Runtime', f'{ort}/LICENSE', '2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c'),
        ('ONNX Runtime notices', f'{ort}/ThirdPartyNotices.txt', 'e9e90971a8e75a9a8ac0c6412e29c1202d079998389915aa485f46c816c3b4cc'),
    ]:
        fetch(f'https://raw.githubusercontent.com/{source}', digest, 1_000_000, BUILD / 'notices' / name)


def package_models(platform_name, models):
    if (models / 'training.json').is_file():
        verify_models(models)
    files = [models / name for name in ('mbd.onnx', 'uvdoc.onnx')]
    if not all(path.is_file() and path.stat().st_size for path in files):
        raise SystemExit(f'Missing scan models in {models}. Run make train or set ONESHOTSCAN_MODEL_DIR.')
    if platform_name == 'ios':
        for path in files:
            shutil.copyfile(path, MODULE / 'ios' / path.name)
        return

    # The Android runtime needs real paths. Keep one versioned offline pair
    # in the app's private storage and stream the first install from assets.
    assets = MODULE / 'android/generated/assets/models'
    assets.mkdir(parents=True, exist_ok=True)
    for path in files:
        # Android's asset merger expands .gz files and strips the suffix.
        # Package the model directly and let the bundle compress it.
        shutil.copyfile(path, assets / path.name)
    android_vulkan.convert(BUILD, assets)
    (assets / 'version').write_text(android_vulkan.model_version(assets))


def build(target, kind, env):
    features = 'scanner,oneshotscan/android-vulkan' if target == 'aarch64-linux-android' else 'scanner'
    run('cargo', 'rustc', '--manifest-path', 'pdf/Cargo.toml', '--lib', '--release', '--locked',
        '--features', features, '--target', target, '--crate-type', kind, env=env)
    return BUILD / target / 'release'


def android(env):
    run('node', 'android-assets.js')
    ndk = Path(env['ANDROID_NDK_HOME']) if 'ANDROID_NDK_HOME' in env else Path(env['ANDROID_HOME']) / 'ndk/27.1.12297006'
    tools = ndk / 'toolchains/llvm/prebuilt' / f'{platform.system().lower()}-x86_64/bin'
    maven = 'https://repo.maven.apache.org/maven2'
    opencv = fetch(f'{maven}/org/opencv/opencv/4.13.0/opencv-4.13.0.aar',
                   'a8c9b0929d8d6367bb476320a1f36587db2b57ea18d8f7521ce509514903ca04',
                   130_000_000, DOWNLOADS / 'opencv-4.13.0.aar')
    ort = fetch(f'{maven}/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/onnxruntime-android-1.23.2.aar',
                '82048d1f462218adae4ba76477089ab0ba76093d84f733540066db1a8ba6b827',
                40_000_000, DOWNLOADS / 'ort-1.23.2.aar')
    with zipfile.ZipFile(opencv) as cv, zipfile.ZipFile(ort) as runtime:
        headers = 'prefab/modules/opencv_java4/include'
        for name in cv.namelist():
            if name.startswith(headers + '/'):
                cv.extract(name, BUILD)
        for abi, target in [('arm64-v8a', 'aarch64-linux-android'), ('x86_64', 'x86_64-linux-android')]:
            dest = MODULE / 'android/src/main/jniLibs' / abi
            dest.mkdir(parents=True, exist_ok=True)
            for archive, name in [(cv, 'libopencv_java4.so'), (runtime, 'libonnxruntime.so')]:
                with archive.open(f'jni/{abi}/{name}') as src, (dest / name).open('wb') as dst:
                    shutil.copyfileobj(src, dst)
            compiler = tools / f'{target}24-clang'
            if abi == 'arm64-v8a':
                android_vulkan.compile_bridge(BUILD, dest, compiler, MODULE / 'android/uvdoc.cpp')
            triple = target.replace('-', '_')
            config = dict(env, ORT_LIB_LOCATION=str(dest), OPENCV_LINK_PATHS=str(dest),
                          OPENCV_INCLUDE_PATHS=str(BUILD / headers), OPENCV_LINK_LIBS='opencv_java4',
                          RUSTFLAGS=f'-C linker={compiler} -C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,--no-undefined')
            config[f'CC_{triple}'] = str(compiler)
            config[f'CXX_{triple}'] = str(compiler) + '++'
            config[f'AR_{triple}'] = str(tools / 'llvm-ar')
            config[f'CXXSTDLIB_{triple}'] = 'c++_shared'
            binaries = build(target, 'cdylib', config)
            shutil.copyfile(binaries / 'libscan_pdf.so', dest / 'libscan_pdf.so')


def ios_arm64(source, output):
    lipo = ('xcrun', 'lipo') if sys.platform == 'darwin' else ('llvm-lipo',)
    run(*lipo, source, '-thin', 'arm64', '-output', output)


def prepare_ios_runtime():
    # The NuGet distribution includes the static iPhone library for the ONNX C API.
    # Pin it independently of the CocoaPods download host.
    package = fetch('https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/'
                    'microsoft.ml.onnxruntime.1.22.0.nupkg',
                    'd571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a',
                    130_000_000, DOWNLOADS / 'onnxruntime-ios-1.22.0.nupkg')
    with zipfile.ZipFile(package) as nuget:
        framework = nuget.read('runtimes/ios/native/onnxruntime.xcframework.zip')
    with zipfile.ZipFile(io.BytesIO(framework)) as xc:
        binary = xc.extract('onnxruntime.xcframework/ios-arm64/onnxruntime.framework/onnxruntime', BUILD)
    ios_arm64(binary, MODULE / 'ios/libonnxruntime.a')


def prepare_ios_opencv():
    archive = fetch('https://github.com/opencv/opencv/releases/download/4.13.0/opencv-4.13.0-ios-framework.zip',
                    '7ac1a77d21aa9556422e08d8b7ffcc30dfa9ebc0351a0ff32216395e8b14bede',
                    100_000_000, DOWNLOADS / 'opencv-ios-4.13.0.zip')
    base = BUILD / 'opencv-ios'
    prefix = 'opencv2.framework/Versions/A/'
    with zipfile.ZipFile(archive) as cv:
        for name in cv.namelist():
            if name.startswith(prefix + 'Headers/') or name == prefix + 'opencv2':
                cv.extract(name, base)
    include = base / 'include'
    include.mkdir(exist_ok=True)
    if not (include / 'opencv2').exists():
        (include / 'opencv2').symlink_to(Path('..') / prefix / 'Headers', target_is_directory=True)
    ios_arm64(base / prefix / 'opencv2', base / 'libopencv2.a')


def ios(env):
    base = BUILD / 'opencv-ios'
    include = base / 'include'
    if not (include / 'opencv2/core.hpp').is_file() or not (base / 'libopencv2.a').is_file():
        raise SystemExit('Missing iOS OpenCV files. Run the iOS dependency step first.')
    if not (MODULE / 'ios/libonnxruntime.a').is_file():
        raise SystemExit('Missing iOS ONNX Runtime. Run the iOS dependency step first.')
    # The scanner pod supplies the ONNX C API at final link.
    xcode = Path(output('xcode-select', '-p'))
    env.setdefault('LIBCLANG_PATH', str(xcode / 'Toolchains/XcodeDefault.xctoolchain/usr/lib'))
    env.update(IPHONEOS_DEPLOYMENT_TARGET='15.1', ORT_LIB_LOCATION=str(base),
               OPENCV_INCLUDE_PATHS=str(include), OPENCV_LINK_PATHS=str(base),
               OPENCV_LINK_LIBS='static=libopencv2.a', CXXSTDLIB_aarch64_apple_ios='c++')
    binaries = build('aarch64-apple-ios', 'staticlib', env)
    shutil.copyfile(binaries / 'libscan_pdf.a', MODULE / 'ios/libscan_pdf.a')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', choices=['android', 'ios'])
    parser.add_argument('--ios-step', choices=['dependencies', 'models', 'native'],
                        help='Run one part of the iOS build in its own environment.')
    args = parser.parse_args()
    if args.ios_step and args.platform != 'ios':
        parser.error('--ios-step requires ios')
    models = Path(os.environ.get('ONESHOTSCAN_MODEL_DIR', MOBILE.parent / '.build/models')).resolve()
    os.chdir(MOBILE)
    if args.ios_step in (None, 'models'):
        package_models(args.platform, models)
    if args.platform == 'ios' and args.ios_step in (None, 'dependencies'):
        prepare_ios_opencv()
        prepare_ios_runtime()
    if args.ios_step in (None, 'native'):
        environment = dict(os.environ, CARGO_TARGET_DIR=str(BUILD), ORT_PREFER_DYNAMIC_LINK='1')
        if args.platform == 'android':
            android(environment)
        else:
            ios(environment)
    if args.ios_step in (None, 'dependencies'):
        native_notices(args.platform)
        run('node', 'notices.js', args.platform)
