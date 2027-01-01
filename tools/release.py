"""Build, smoke-test and archive a native scanner with already trained models."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

from native import ORT_HASHES, build_native, cargo_env, compiler_env, fetch, host_target, output, run, sha256


def verify_models(directory):
    receipt = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    for name in ("uvdoc", "mbd"):
        model = directory / f"{name}.onnx"
        if sha256(model) != receipt["models"][name]["onnx_sha256"]:
            raise ValueError(f"Trained model does not match its receipt: {model}")


def build_scanner(target, models, build, jobs, version, env):
    cargo_dir = build / "cargo"
    env = dict(env, CARGO_TARGET_DIR=str(cargo_dir), ONESHOTSCAN_BUILD_ID=version)
    cargo = ("cargo", "build", "--locked", "--release", "--target", target, "--jobs", str(jobs))
    target_key = target.replace("-", "_")
    flags = f"CARGO_TARGET_{target_key.upper()}_RUSTFLAGS"
    linux = target.endswith("-linux-gnu")
    binary = cargo_dir / target / "release" / ("oneshotscan.exe" if os.name == "nt" else "oneshotscan")

    features = "embedded-models"
    if target == "x86_64-unknown-linux-gnu":
        worker_env = dict(env, **{flags: "-C target-feature=-crt-static"})
        run(*cargo, "--no-default-features", "--features", "cuda-worker", env=worker_env)
        worker = build / "cuda-worker"
        shutil.copyfile(binary, worker)
        env["ONESHOTSCAN_CUDA_WORKER"] = str(worker)
        features = "embedded-cuda-worker"

    if linux:
        env[flags] = "-C target-feature=+crt-static"

    if target == "aarch64-unknown-linux-gnu":
        # GNU ld scans static archives in order. OpenCV's cc wrapper emits
        # libstdc++ before libopencv_core, which still needs exception symbols.
        # Move OpenCV's entry after the pkg-config libraries; leave ORT's intact.
        env[f"CXXSTDLIB_{target_key}"] = ""
        env["OPENCV_LINK_LIBS"] = "+stdc++"

    env["ONESHOTSCAN_MODEL_DIR"] = str(models)
    run(*cargo, "--no-default-features", "--features", features, env=env)
    return binary


def opencv_notices(native, destination):
    source = native / "opencv-source"
    files = {
        "OpenCV.txt": "LICENSE",
        "libjpeg-turbo.md": "3rdparty/libjpeg-turbo/LICENSE.md",
        "libjpeg-IJG.txt": "3rdparty/libjpeg-turbo/README.ijg",
        "libpng.txt": "3rdparty/libpng/LICENSE",
        "zlib.txt": "3rdparty/zlib/LICENSE",
    }
    native_notices = destination / "native"
    native_notices.mkdir()
    for name, path in files.items():
        shutil.copyfile(source / path, native_notices / name)


def notices(native, destination, target, env):
    opencv_notices(native, destination)
    native_notices = destination / "native"
    # The static ONNX archives omit notices. These are taken from the
    # corresponding official wheel without installing or executing it.
    wheel = fetch(
        "https://files.pythonhosted.org/packages/8c/60/16d219b8868cc8e8e51a68519873bdb9f5f24af080b62e917a13fff9989b/"
        "onnxruntime-1.22.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "6964a975731afc19dc3418fad8d4e08c48920144ff590149429a5ebe0d15fb3c",
        16_406_377, native / "downloads/onnxruntime-notices.whl",
    )
    with zipfile.ZipFile(wheel) as source_wheel:
        (native_notices / "ONNXRuntime.txt").write_bytes(source_wheel.read("onnxruntime/LICENSE"))
        (native_notices / "ONNXRuntime-ThirdParty.txt").write_bytes(
            source_wheel.read("onnxruntime/ThirdPartyNotices.txt")
        )

    if target.endswith("-linux-gnu") and shutil.which("dpkg-query"):
        shutil.copyfile("/usr/share/doc/libc6/copyright", native_notices / "glibc.txt")
        shutil.copyfile("/usr/share/doc/libstdc++6/copyright", native_notices / "GCC-runtime.txt")
    rust_notices(destination, target, env)


def rust_notices(destination, target, env):
    metadata = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1",
                                 "--filter-platform", target, env=env))
    for package in metadata["packages"]:
        if not (package["source"] or "").startswith("registry+"):
            continue

        folder = Path(package["manifest_path"]).parent
        license_dir = destination / "rust" / f'{package["name"]}-{package["version"]}'
        for file in folder.iterdir():
            if file.is_file() and file.name.startswith(("LICENSE", "COPYING", "NOTICE")):
                license_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, license_dir / file.name)


def windows_redistributables(payload, target, env):
    arch = "arm64" if target.startswith("aarch64") else "x64"
    redist = Path(env["VCTOOLSREDISTDIR"]) / arch
    crt = sorted(redist.glob("Microsoft.VC*.CRT"))
    if len(crt) != 1 or not (crt[0] / "vcruntime140.dll").is_file():
        raise RuntimeError(f"Cannot find the app-local Microsoft C/C++ redistributables under {redist}")

    for dll in crt[0].glob("*.dll"):
        shutil.copy2(dll, payload / dll.name)

    # Import DirectML from Windows itself. The shipped CRT DLLs above come
    # from Microsoft's designated redistributable directory, not System32.


def smoke(payload, target, version, env):
    binary = payload / ("oneshotscan.exe" if os.name == "nt" else "oneshotscan")
    if target.endswith("-linux-gnu"):
        run("sh", "tools/check-static.sh", binary)
    elif target.endswith("-apple-darwin"):
        libraries = output("otool", "-L", binary).splitlines()[1:]
        for line in libraries:
            if not line.lstrip().startswith(("/usr/lib/", "/System/Library/")):
                raise RuntimeError(f"Non-system macOS dependency: {line}")
    else:
        # On Windows CreateProcess searches the caller's PATH, not env's PATH.
        # Resolve the MSVC utility in the selected developer environment first.
        dumpbin = shutil.which("dumpbin.exe", path=env["PATH"])
        if not dumpbin:
            raise RuntimeError("Cannot find dumpbin.exe in the selected Visual Studio toolchain")

        imports = output(dumpbin, "/NOLOGO", "/DEPENDENTS", binary, env=env)
        dlls = re.findall(r"^[ \t]+(\S+\.dll)[ \t]*$", imports, flags=re.MULTILINE | re.IGNORECASE)
        if not dlls:
            raise RuntimeError("Could not inspect Windows import table")

        system = Path(env["SYSTEMROOT"]) / "System32"
        for dll in dlls:
            name = dll.lower()
            if name.startswith(("msvcp", "vcruntime", "concrt")) and not (payload / dll).is_file():
                raise RuntimeError(f"Unbundled Microsoft CRT library: {dll}")
            if not (name.startswith("api-ms-") or (system / dll).is_file() or (payload / dll).is_file()):
                raise RuntimeError(f"Non-system Windows dependency: {dll}")

    clean = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "ONESHOTSCAN_GPU_LIBRARY"):
        clean.pop(name, None)
    if os.name == "nt":
        clean["PATH"] = str(Path(clean["SYSTEMROOT"]) / "System32")

    if output(binary, "--version", env=clean) != f"oneshotscan {version}":
        raise RuntimeError("Unexpected build identifier")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        photo = root / "page.one ä.jpg"
        shutil.copyfile("docs/examples/creased-paper-input.jpg", photo)
        original = sha256(photo)
        pdf, png = root / "page.one ä.scan.pdf", root / "page.one ä.scan.png"
        flags = (photo, "--device", "cpu", "--threads", "2", "--long-edge", "760")
        run(binary, *flags, "--raw-output", "--artifacts", root / "receipt", env=clean)
        data = png.read_bytes()
        if pdf.exists() or not data.startswith(b"\x89PNG\r\n\x1a\n") or data != (root / "receipt/corrected.png").read_bytes():
            raise RuntimeError("Invalid lossless scan")

        run(binary, *flags, env=clean)
        data = pdf.read_bytes()
        if not data.startswith(b"%PDF-") or b"/DCTDecode" not in data or b"/Count 1" not in data:
            raise RuntimeError("Expected a one-page PDF with an embedded JPEG")

        for command in (flags, (*flags, "--overwrite", "--output", photo)):
            if subprocess.run((binary, *command), env=clean).returncode == 0:
                raise RuntimeError("Unexpectedly allowed to overwrite a file")

        if sha256(photo) != original:
            raise RuntimeError("Original photo was modified")


def package(payload, target, tag, destination):
    platform = next(os_name for os_name in ("linux", "windows", "macos")
                    if ("darwin" if os_name == "macos" else os_name) in target)
    arch = "arm64" if target.startswith("aarch64") else "x86_64"
    name = f"oneshotscan-{platform}-{arch}-{tag}"
    if platform == "windows":
        archive = destination / f"{name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for item in sorted(payload.rglob("*")):
                if item.is_file():
                    bundle.write(item, item.relative_to(payload).as_posix())
    else:
        archive = destination / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=6) as bundle:
            for item in sorted(payload.iterdir()):
                bundle.add(item, arcname=item.name)

    archive.with_name(archive.name + ".sha256").write_text(
        f"{sha256(archive)}  {archive.name}\n", encoding="ascii", newline="\n"
    )
    print(archive, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=ORT_HASHES)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--build-dir", type=Path, default=Path(".build/release"))
    parser.add_argument("--output", type=Path, default=Path("release-assets"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if re.fullmatch(r"[a-f0-9]{10}-\d{4}-\d{2}-\d{2}", args.tag) is None:
        parser.error("release tag must be ten commit hex digits followed by YYYY-MM-DD")
    if host_target() != args.target:
        parser.error(f"requires a native runner for {args.target}")

    target = args.target
    models, build, destination = (path.resolve() for path in (args.models, args.build_dir, args.output))
    verify_models(models)
    version = args.tag.replace("-", " ", 1)
    env = compiler_env(target)
    native = build / target / "native"
    build_native(native, target, args.jobs, env)

    env = cargo_env(native, target, env)
    binary = build_scanner(target, models, build / target, args.jobs, version, env)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build / target) as directory:
        payload = Path(directory)
        shutil.copy2(binary, payload / binary.name)
        shutil.copy2("LICENSE", payload)
        shutil.copy2("THIRD_PARTY.md", payload)
        shutil.copy2(models / "training.json", payload)
        shutil.copytree("licenses", payload / "licenses")
        notices(native, payload / "licenses", target, env)
        if os.name == "nt":
            windows_redistributables(payload, target, env)

        smoke(payload, target, version, env)
        if target == "x86_64-unknown-linux-gnu":
            # In addition to portable smoke, retain CUDA fallback coverage.
            run("sh", "tools/smoke.sh", payload / binary.name)

        package(payload, target, args.tag, destination)


if __name__ == "__main__":
    main()
