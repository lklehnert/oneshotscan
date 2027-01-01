"""Build the ARM64 Vulkan backend and the FP32 UVDoc graph for Android."""
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import zipfile

from native import fetch, run, sha256

VERSION = '20261020'
CONVERTERS = {
    'macos': '03ed124a4d9351c3bcadbd7bdef1f59851746bfcf80bd87b01aa766abb2766f7',
    'linux': '6cfff631178e02e62542e72bf14e0045dfce62095bbc1f633176e9c0778ab8a6',
    'linux-aarch64': '15621b585d80bb0c49c7c52ca9b95e04221034332f532448a3e8a4ec94e84502',
}


MODEL_FILES = ('mbd.onnx', 'uvdoc.onnx', 'uvdoc.ncnn.param', 'uvdoc.ncnn.bin')


def model_version(directory):
    # Both pathlib.Path in the asset staging area and zipfile.Path in the AAB.
    version = VERSION + ''.join(sha256(directory / name) for name in MODEL_FILES)
    return hashlib.sha256(version.encode()).hexdigest()


def convert(build: Path, models: Path):
    host = 'macos' if platform.system() == 'Darwin' else 'linux'
    if host == 'linux' and platform.machine() == 'aarch64':
        host = 'linux-aarch64'
    name = f'pnnx-{VERSION}-{host}'
    archive = fetch(f'https://github.com/pnnx/pnnx/releases/download/{VERSION}/{name}.zip',
                    CONVERTERS[host], 65_000_000, build / 'downloads' / f'{name}.zip')
    # pnnx also emits intermediate models and Python wrappers. Only package
    # the two ncnn files. Retain the original ONNX graph for the CPU fallback.
    with tempfile.TemporaryDirectory(dir=build) as temp:
        with zipfile.ZipFile(archive) as source:
            converter = Path(source.extract(f'{name}/pnnx', temp))
        converter.chmod(0o755)
        shutil.copyfile(models / 'uvdoc.onnx', Path(temp) / 'uvdoc.onnx')
        subprocess.run([converter, 'uvdoc.onnx', 'fp16=0'], cwd=temp, check=True)
        for suffix in ('param', 'bin'):
            filename = f'uvdoc.ncnn.{suffix}'
            shutil.copyfile(Path(temp) / filename, models / filename)


def compile_bridge(build: Path, dest: Path, compiler: Path, source: Path):
    name = f'ncnn-{VERSION}-android-vulkan-shared'
    archive = fetch(f'https://github.com/Tencent/ncnn/releases/download/{VERSION}/{name}.zip',
                    '1b01048590564bae1c3d2d2a2b37ff101d50ad86c2cd2dc862bce7087905444d',
                    35_000_000, build / 'downloads' / f'{name}.zip')
    fetch(f'https://raw.githubusercontent.com/Tencent/ncnn/{VERSION}/LICENSE.txt',
          '7c974bac98848df46be1af5bdaa3c3c9c01f6082a90f55caeb7f60c6208aa255',
          1_000_000, build / 'notices/ncnn')
    prefix = f'{name}/arm64-v8a/'
    with zipfile.ZipFile(archive) as package:
        for member in package.namelist():
            if member.startswith(prefix + 'include/') or member == prefix + 'lib/libncnn.so':
                package.extract(member, build)
    root = build / prefix
    shutil.copyfile(root / 'lib/libncnn.so', dest / 'libncnn.so')
    run(str(compiler) + '++', '-std=c++17', '-O3', '-shared', '-fPIC', '-Wl,-z,max-page-size=16384',
        '-Wl,--no-undefined', '-I', root / 'include/ncnn', source, '-L', dest, '-lncnn',
        '-o', dest / 'libscan_vulkan.so')
