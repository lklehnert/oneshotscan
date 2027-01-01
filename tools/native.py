"""Build the pinned OpenCV and ONNX Runtime libraries for a native target."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile


ORT_HASHES = {
    "x86_64-unknown-linux-gnu": "ed1716de95974bf47ab0223ca33734a0b5a5d09a181225d0e8ed62d070aea893",
    "aarch64-unknown-linux-gnu": "24e4760207136fc50b854bb5012ab81de6189039cf6d4fd3f5b8d3db7e929f1e",
    "x86_64-apple-darwin": "e0538783248bbb77d2e97556134b8cc47cfc35ac3d762067d51eaf8355c0f48e",
    "aarch64-apple-darwin": "00fbfd6f08bac2a4e28c66723af900d58d1b4b1c73efba6290637cd3019883d5",
    "x86_64-pc-windows-msvc": "540d19b3379fda6fb8f7280d8c15efde20ed225a67a357a6dae38c4300fe190d",
    "aarch64-pc-windows-msvc": "9e6edacc42af2616c863ea5fb4d74e9f260e9a9530e12c5a91da33f7e830a0cf",
}


def run(*command, env=None):
    subprocess.run(command, env=env, check=True)


def output(*command, env=None):
    return subprocess.check_output(command, env=env, text=True).strip()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, digest, limit, archive):
    if not archive.is_file():
        archive.parent.mkdir(parents=True, exist_ok=True)
        part = archive.with_suffix(".part")
        run("curl", "-fsSL", "--retry", "2", "--max-time", "180",
            "--max-filesize", str(limit), url, "-o", part)
        if sha256(part) != digest:
            raise ValueError(f"Checksum mismatch: {url}")

        part.replace(archive)

    if sha256(archive) != digest:
        raise ValueError(f"Checksum mismatch: {archive}")

    return archive


def extract(archive, directory, prefix):
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source:
        for item in source:
            if item.name.startswith(prefix + "/"):
                stripped = item.replace(name=item.name[len(prefix) + 1:])
                source.extract(stripped, directory, filter="data")


def host_target():
    return next(line.removeprefix("host: ") for line in output("rustc", "-vV").splitlines()
                if line.startswith("host: "))


def compiler_env(target):
    env = os.environ.copy()
    if target.endswith("-apple-darwin"):
        env["MACOSX_DEPLOYMENT_TARGET"] = "14.0"
        xcode = Path(output("xcode-select", "-p"))
        env.setdefault("LIBCLANG_PATH", str(xcode / "Toolchains/XcodeDefault.xctoolchain/usr/lib"))

    if target.endswith("-windows-msvc"):
        installer = Path(env["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/Installer"
        visual_studio = output(installer / "vswhere.exe", "-latest", "-products", "*",
                               "-property", "installationPath")
        if not visual_studio:
            raise RuntimeError("No Visual Studio installation found")

        vcvars = Path(visual_studio) / "VC/Auxiliary/Build/vcvarsall.bat"
        arch = "arm64" if target.startswith("aarch64") else "x64"
        command = f'"{env["COMSPEC"]}" /d /u /s /c "call "{vcvars}" {arch} >nul && set"'
        settings = subprocess.check_output(command, env=env, encoding="utf-16-le")
        for line in settings.splitlines():
            key, sep, value = line.partition("=")
            if key and sep:
                env[key.upper()] = value

        if "LIBCLANG_PATH" in env:
            llvm = Path(env["LIBCLANG_PATH"])
        else:
            llvm = Path(env.get("PROGRAMFILES", r"C:\Program Files")) / "LLVM/bin"
            if not (llvm / "libclang.dll").is_file():
                clang = shutil.which("clang", path=env["PATH"])
                if clang:
                    llvm = Path(clang).parent

        if not (llvm / "libclang.dll").is_file():
            raise RuntimeError(f"Install native LLVM with libclang or set LIBCLANG_PATH to its bin directory: {llvm}")

        env["LIBCLANG_PATH"] = str(llvm)
        env["PATH"] = str(llvm) + os.pathsep + env["PATH"]

    return env


def build_native(root, target, jobs, env):
    ort = fetch(
        f"https://cdn.pyke.io/0/pyke:ort-rs/ms@1.22.0/{target}.tgz",
        ORT_HASHES[target], 120_000_000, root / "downloads" / f"ort-{target}.tgz",
    )
    extract(ort, root / "ort", "onnxruntime")
    build_opencv(root, target, jobs, env)


def build_opencv(root, target, jobs, env):
    source = root / "opencv-source"
    build = root / "opencv-build"
    install = root / "opencv"
    downloads = root / "downloads"

    opencv = fetch(
        "https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.13.0",
        "1d40ca017ea51c533cf9fd5cbde5b5fe7ae248291ddf2af99d4c17cf8e13017d",
        150_000_000, downloads / "opencv.tar.gz",
    )
    extract(opencv, source, "opencv-4.13.0")

    options = [
        "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_INSTALL_PREFIX={install.as_posix()}",
        "-DOPENCV_LIB_INSTALL_PATH=lib", "-DOPENCV_3P_LIB_INSTALL_PATH=lib/opencv4/3rdparty",
        "-DBUILD_SHARED_LIBS=OFF", "-DBUILD_LIST=core,imgproc,imgcodecs",
        "-DBUILD_TESTS=OFF", "-DBUILD_PERF_TESTS=OFF", "-DBUILD_EXAMPLES=OFF", "-DBUILD_opencv_apps=OFF",
        "-DWITH_IPP=OFF", "-DWITH_OPENCL=OFF", "-DWITH_ITT=OFF", "-DWITH_ADE=OFF", "-DWITH_FFMPEG=OFF",
        "-DWITH_GSTREAMER=OFF", "-DWITH_OPENEXR=OFF", "-DWITH_TIFF=OFF", "-DWITH_WEBP=OFF",
        "-DWITH_JASPER=OFF", "-DWITH_OPENJPEG=OFF", "-DWITH_AVIF=OFF", "-DWITH_JPEGXL=OFF", "-DWITH_GIF=OFF",
        "-DWITH_GDAL=OFF", "-DWITH_JPEG=ON", "-DBUILD_JPEG=ON", "-DWITH_PNG=ON", "-DBUILD_PNG=ON",
        "-DBUILD_ZLIB=ON", "-DWITH_LAPACK=OFF", "-DWITH_TBB=OFF", "-DWITH_OPENMP=OFF",
    ]
    windows = target.endswith("-windows-msvc")
    wasm = target == "wasm32-unknown-emscripten"
    if wasm:
        options.extend([
            "-DCMAKE_C_FLAGS=-msimd128 -sSUPPORT_LONGJMP=wasm",
            "-DCMAKE_CXX_FLAGS=-msimd128 -fwasm-exceptions -Wno-deprecated-declarations",
            "-DCPU_BASELINE=", "-DCPU_DISPATCH=", "-DWITH_PTHREADS_PF=OFF",
            "-DBUILD_opencv_js=OFF", "-DBUILD_WITH_DEBUG_INFO=OFF", "-DENABLE_LIBJPEG_TURBO_SIMD=OFF",
        ])
    elif windows:
        # Use the compiler installed with the selected MSVC standard library.
        # Keep LLVM for bindgen and assembly only; the runner's clang-cl can
        # be older than the STL headers support.
        options.extend([
            "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl",
            "-DBUILD_WITH_STATIC_CRT=OFF",
        ])
        if target.startswith("aarch64"):
            # OpenCV can otherwise select its separate Carotene HAL, which
            # relies on GNU ARM intrinsics and nonstandard math definitions.
            options.append("-DWITH_CAROTENE=OFF")
    else:
        options.append("-DOPENCV_GENERATE_PKGCONFIG=ON")

    if target == "aarch64-unknown-linux-gnu":
        # OpenCV's generated static pkg-config metadata fails to resolve the
        # optional KleidiCV HAL. Keep ARM SIMD through OpenCV's normal kernels.
        options.append("-DWITH_KLEIDICV=OFF")

    if target.endswith("-apple-darwin"):
        options.append("-DWITH_APPLE_IMAGEIO=OFF")

    configure = ["emcmake", "cmake"] if wasm else ["cmake"]
    run(*configure, "-S", source, "-B", build, "-G", "Ninja", *options, env=env)
    run("cmake", "--build", build, "--parallel", str(jobs), env=env)
    if not windows and not wasm:
        run("cmake", "--build", build, "--target", "gen-pkgconfig", env=env)

    run("cmake", "--install", build, env=env)


def cargo_env(root, target, env):
    install = root / "opencv"
    result = dict(env, ORT_LIB_LOCATION=str(root / "ort/lib"))
    if not target.endswith("-windows-msvc"):
        return dict(result, PKG_CONFIG_LIBDIR=str(install / "lib/pkgconfig"), OPENCV4_STATIC="1")

    libraries = []
    for name in ["opencv_imgcodecs", "opencv_imgproc", "opencv_core", "libjpeg-turbo", "libpng", "zlib"]:
        matches = list(install.rglob(f"{name}*.lib"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one static OpenCV library for {name}: {matches}")

        libraries.append(matches[0])

    result["OPENCV_INCLUDE_PATHS"] = str(install / "include")
    result["OPENCV_LINK_PATHS"] = ",".join(dict.fromkeys(str(lib.parent) for lib in libraries))
    result["OPENCV_LINK_LIBS"] = ",".join(f"static={lib.stem}" for lib in libraries)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("jobs", type=int)
    parser.add_argument("--target", required=True, choices=ORT_HASHES)
    args = parser.parse_args()
    build_native(args.directory.resolve(), args.target, args.jobs, compiler_env(args.target))
