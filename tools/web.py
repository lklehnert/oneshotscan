"""Build a self-contained static browser scanner with locally trained models."""

import argparse
import gzip
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

from native import build_opencv, fetch, run
from release import opencv_notices, rust_notices, verify_models


TARGET = "wasm32-unknown-emscripten"
ORT_VERSION = "1.31.1"


def build_scanner(build, jobs):
    install = build / "opencv"
    stamp = install / ".ready"
    if not stamp.exists() or stamp.stat().st_mtime < Path("tools/native.py").stat().st_mtime:
        build_opencv(build, TARGET, jobs, os.environ)
        stamp.touch()

    libs = ["opencv_imgcodecs", "opencv_imgproc", "opencv_core", "libjpeg-turbo", "libpng", "zlib"]
    cargo = build / "cargo"
    env = dict(os.environ,
               CARGO_TARGET_DIR=str(cargo),
               OPENCV_INCLUDE_PATHS=str(install / "include/opencv4"),
               OPENCV_LINK_PATHS=f"{install}/lib,{install}/lib/opencv4/3rdparty",
               # The opencv crate removes the lib prefix and .a suffix.
               OPENCV_LINK_LIBS=",".join(f"static=lib{lib}.a" for lib in libs),
               CXXSTDLIB_wasm32_unknown_emscripten="c++",
               CXXFLAGS_wasm32_unknown_emscripten="-msimd128 -fwasm-exceptions -Wno-deprecated-declarations",
               CARGO_TARGET_WASM32_UNKNOWN_EMSCRIPTEN_RUSTFLAGS="-C target-feature=+simd128")
    run("cargo", "build", "--locked", "--no-default-features", "--release",
        "--target", TARGET, "--jobs", str(jobs), env=env)
    return cargo / TARGET / "release"


def package_runtime(build, site):
    downloads = build / "downloads"
    archive = fetch(
        f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz",
        "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c",
        40_000_000, downloads / "ort.tgz",
    )
    with tarfile.open(archive) as source:
        for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
            with source.extractfile(f"package/dist/{name}") as stream:
                (site / name).write_bytes(stream.read())

    licenses = site / "licenses"
    shutil.copytree("licenses", licenses)
    opencv_notices(build, licenses)
    rust_notices(licenses, TARGET, os.environ)
    shutil.copyfile(Path(shutil.which("emcc")).resolve().parent / "LICENSE", licenses / "Emscripten.txt")
    for name, local, digest in (
        ("LICENSE", "ort-license.txt", "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c"),
        ("ThirdPartyNotices.txt", "ort-notices.txt", "143764b952fdb1a7c69ce653bfba74a7744d6a8a573bfb73e235fba356c83de3"),
    ):
        src = fetch(f"https://raw.githubusercontent.com/microsoft/onnxruntime/v{ORT_VERSION}/{name}",
                    digest, 1_000_000, downloads / local)
        shutil.copyfile(src, licenses / local)


def package(build, models, scanner, site):
    for name in ("LICENSE", "THIRD_PARTY.md", "web/index.html", "web/style.css", "web/app.js", "web/worker.js"):
        shutil.copyfile(name, site / Path(name).name)
    for name in ("oneshotscan.js", "oneshotscan.wasm"):
        shutil.copyfile(scanner / name, site / name)
    package_runtime(build, site)
    for name in ("uvdoc", "mbd", "foreground-mask", "print-tangent", "baselines"):
        source = models if name in ("uvdoc", "mbd") else Path("src/assets")
        # A plain .bin response also works on servers without gzip negotiation.
        with (source / f"{name}.onnx").open("rb") as data:
            with gzip.GzipFile(site / f"{name}.onnx.bin", "wb", compresslevel=2, mtime=0) as out:
                shutil.copyfileobj(data, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(".build/models"))
    parser.add_argument("--build", type=Path, default=Path(".build/web"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    build = args.build.resolve()
    if (args.models / "training.json").is_file():
        verify_models(args.models)
    for model in ("uvdoc.onnx", "mbd.onnx"):
        if not (args.models / model).is_file():
            parser.error(f"Missing {args.models / model}. Run make train or pass --models.")
    scanner = build_scanner(build, args.jobs)
    site = build / "site"
    with tempfile.TemporaryDirectory(dir=build) as temp:
        stage = Path(temp) / "site"
        stage.mkdir()
        package(build, args.models, scanner, stage)
        if site.exists():
            site.rename(Path(temp) / "previous")
        stage.rename(site)
    print(f"Browser scanner ready in {site}")


if __name__ == "__main__":
    main()
