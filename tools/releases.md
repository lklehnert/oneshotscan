# Release packages

[Download a release](https://github.com/lklehnert/oneshotscan/releases) ·
[Mobile signing](../mobile/README.md#signed-builds) · [App Store submission](../mobile/ci/app-store.md)

| Platform | Architectures | Package |
| --- | --- | --- |
| Linux | x86-64, ARM64 | `.tar.gz` with a statically linked executable |
| macOS 14+ | Intel, Apple silicon | `.tar.gz` with an executable linked only to OS libraries and frameworks |
| Windows 11 | x86-64, ARM64 | `.zip` with `oneshotscan.exe` and its app-local Microsoft C/C++ runtime |
| Android | ARM64, x86-64 | Signed `.aab` for Google Play |
| iOS | ARM64 | Signed `.ipa` for App Store Connect |

All desktop archives include statically linked OpenCV and ONNX Runtime.
On Windows keep the DLLs beside `oneshotscan.exe`.

## Build a desktop archive

Build on the target OS and architecture. Install Python 3.12+, stable Rust,
CMake, Ninja and the platform tools below.

| System | Additional tools |
| --- | --- |
| Linux | C/C++ toolchain, pkg-config, libclang and, on x86-64, Poppler for the PDF test |
| macOS | Xcode and pkg-config |
| Windows | Visual Studio, Windows SDK and native LLVM compatible with the MSVC headers. Set `LIBCLANG_PATH` to LLVM's `bin` directory for a custom installation. |

Supply `mbd.onnx`, `uvdoc.onnx` and `training.json` from the same
[training run](training.md). The packaging script checks their hashes,
builds the executable and tests PNG and PDF output.

On Linux x86-64, run the following from the repository root.

```sh
tag="$(git rev-parse HEAD | cut -c1-10)-$(git show -s --format=%cs HEAD)"
python3.12 tools/release.py --target x86_64-unknown-linux-gnu --models .build/models --tag "$tag"
```

The archive and SHA-256 file go in `release-assets/`. Run
`python3.12 tools/release.py --help` for other targets.

## Publish from GitHub Actions

1. [Check](../.github/workflows/check.yml) runs on pull requests and pushes
   to `master`. A push starts [Train and release](../.github/workflows/release.yml)
   once checks pass. A push to `deploy` starts the release directly.
2. The workflow checks the mobile signing secrets before training. The six
   desktop builds use the same models and training record. Android and iOS
   build and verify signed packages from the same commit.
3. The workflow verifies all eight packages and their SHA-256 files, then
   publishes the draft once all uploads succeed. The tag combines the first
   ten commit hash characters and the commit date (`YYYY-MM-DD`).

Runs for a commit execute one at a time. A retry resumes an existing draft
or skips an already published tag. Store submission is a separate manual step.

## Clean up builds

[Clean up builds](../.github/workflows/cleanup.yml) removes Actions copies of
published packages and training files. Temporary uploads expire after one
day even if publication fails. After that, rerun the full workflow.

Successful pushes keep the three newest automatic releases by publication
time. Cleanup preserves tags, manual releases, drafts and prereleases.

For manual cleanup, run **Clean up builds** on `master` to preview both
lists. Select **apply** to delete the selected items. Alternatively, use
Python 3.11+ and an authenticated GitHub CLI.

```sh
python3 tools/prune_ci.py lklehnert/oneshotscan
```

The command previews temporary artifacts from completed runs. Unpublished
builds qualify after one day. Add `--releases` to include old automatic
releases. Repeat the command with `--apply` to delete the listed items.
