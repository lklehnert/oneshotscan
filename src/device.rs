use std::path::Path;
#[cfg(feature = "cuda-worker")]
use std::{ffi::CStr, sync::OnceLock};

#[cfg(any(feature = "embedded-cuda-worker", feature = "cuda-worker"))]
use anyhow::Context;
use anyhow::{Result, ensure};
use clap::ValueEnum;
#[cfg(feature = "cuda-worker")]
use libloading::Library;
#[cfg(feature = "cuda-worker")]
use ort::sys::{ORT_API_VERSION, OrtApi, OrtApiBase};

use crate::progress::ScanProgress;

#[derive(Clone, Copy, ValueEnum)]
pub enum Device {
    Auto,
    Cpu,
    Gpu,
}

const WORKER_MODE: &str = "ONESHOTSCAN_INTERNAL_CUDA_WORKER";
const WORKER_MODELS: &str = "ONESHOTSCAN_INTERNAL_CUDA_MODELS";
const WORKER_OUTPUT: &str = "ONESHOTSCAN_INTERNAL_CUDA_OUTPUT";
const WORKER_ARTIFACTS: &str = "ONESHOTSCAN_INTERNAL_CUDA_ARTIFACTS";
const GPU_UNAVAILABLE: i32 = 75;

pub fn worker_mode() -> bool {
    cfg!(feature = "cuda-worker") && std::env::var_os(WORKER_MODE).is_some()
}

pub fn worker_models() -> Option<std::path::PathBuf> {
    std::env::var_os(WORKER_MODELS).map(Into::into)
}

pub fn worker_output() -> Option<std::path::PathBuf> {
    std::env::var_os(WORKER_OUTPUT).map(Into::into)
}

pub fn worker_artifacts() -> Option<std::path::PathBuf> {
    std::env::var_os(WORKER_ARTIFACTS).map(Into::into)
}

pub fn worker_failure(error: anyhow::Error) -> ! {
    // The parent closes the active terminal line before printing the error.
    println!("scan-error:CUDA inference failed: {error:#}");
    std::process::exit(GPU_UNAVAILABLE);
}

pub fn delegate(
    device: Device,
    library: Option<&Path>,
    models: Option<&Path>,
    output: &Path,
    artifacts: Option<&Path>,
    overwrite: bool,
    progress: &mut ScanProgress,
) -> Result<bool> {
    #[cfg(feature = "embedded-cuda-worker")]
    if gpu_requested(device, library) {
        let error = match launch_worker(models, artifacts.is_some(), progress) {
            Ok((status, directory)) if status.success() => {
                publish_worker_scan(directory.path(), output, artifacts, overwrite)?;
                progress.update(crate::progress::ScanStep::Done);
                println!("{}", output.display());
                return Ok(true);
            }
            // The scanner's own non-CUDA errors exit with 1. Dynamic linker
            // failures and signals are retryable, just like a provider error.
            Ok((status, _)) if status.code() == Some(1) => {
                anyhow::bail!("CUDA worker could not complete the scan ({status})");
            }
            Ok((status, _)) => anyhow::anyhow!("CUDA worker unavailable ({status})"),
            Err(error) => error,
        };

        progress.end_line();
        return match device {
            Device::Auto => {
                eprintln!("GPU unavailable; using CPU ({error:#})");
                Ok(false)
            }
            _ => Err(error).context("requested GPU could not be enabled"),
        };
    }

    let _ = (
        device, library, models, output, artifacts, overwrite, progress,
    );
    Ok(false)
}

#[cfg(feature = "embedded-cuda-worker")]
fn launch_worker(
    models: Option<&Path>,
    artifacts: bool,
    progress: &mut ScanProgress,
) -> Result<(std::process::ExitStatus, tempfile::TempDir)> {
    use std::{
        fs,
        io::{BufRead, BufReader},
        os::unix::fs::PermissionsExt,
        process::{Command, Stdio},
    };

    // The same scanner code runs with the host's libc. A statically linked
    // process cannot reliably load the shared CUDA runtime itself.
    let directory = tempfile::tempdir().context("creating CUDA worker directory")?;
    let executable = directory.path().join("oneshotscan");
    fs::write(&executable, crate::models::worker_image())?;
    fs::set_permissions(&executable, fs::Permissions::from_mode(0o700))?;

    let mut command = Command::new(executable);
    command
        .args(std::env::args_os().skip(1))
        .env(WORKER_MODE, "1")
        .env(WORKER_OUTPUT, directory.path().join("scan"))
        .env_remove(WORKER_ARTIFACTS)
        .stdout(Stdio::piped());

    if artifacts {
        command.env(WORKER_ARTIFACTS, directory.path().join("diagnostics"));
    }

    if models.is_none() {
        for name in ["uvdoc.onnx", "mbd.onnx"] {
            fs::write(directory.path().join(name), crate::models::embedded(name)?)?;
        }
        command.env(WORKER_MODELS, directory.path());
    }

    let mut child = command.spawn().context("running embedded CUDA worker")?;
    let stdout = child
        .stdout
        .take()
        .context("missing CUDA worker progress pipe")?;
    let forwarded = BufReader::new(stdout).split(b'\n').try_for_each(|line| {
        let line = line?;
        if let Ok(line) = std::str::from_utf8(&line) {
            if let Some(error) = line.strip_prefix("scan-error:") {
                progress.end_line();
                eprintln!("{error}");
            } else {
                progress.relay(line);
            }
        }

        Ok::<(), std::io::Error>(())
    });

    let status = child.wait().context("waiting for embedded CUDA worker")?;
    forwarded.context("reading CUDA worker progress")?;
    Ok((status, directory))
}

#[cfg(feature = "embedded-cuda-worker")]
fn publish_worker_scan(
    staging: &Path,
    output: &Path,
    artifacts: Option<&Path>,
    overwrite: bool,
) -> Result<()> {
    use std::{fs, io};

    // A worker that fails late must not leave an output in the way of CPU retry.
    let mut scan = fs::File::open(staging.join("scan"))?;
    crate::pdf::publish(output, overwrite, |file| {
        io::copy(&mut scan, file)?;
        Ok(())
    })
    .with_context(|| format!("writing {}", output.display()))?;
    if let Some(artifacts) = artifacts {
        fs::create_dir(artifacts).with_context(|| format!("creating {}", artifacts.display()))?;
        for entry in fs::read_dir(staging.join("diagnostics"))? {
            let entry = entry?;
            fs::copy(entry.path(), artifacts.join(entry.file_name()))?;
        }
    }

    Ok(())
}

#[cfg(any(feature = "embedded-cuda-worker", feature = "cuda-worker"))]
fn gpu_requested(device: Device, library: Option<&Path>) -> bool {
    match device {
        Device::Cpu => false,
        Device::Gpu => true,
        Device::Auto => {
            library.is_some()
                || std::env::var_os("ONESHOTSCAN_GPU_LIBRARY").is_some()
                || Path::new("/dev/nvidiactl").exists()
        }
    }
}

#[cfg(not(feature = "cuda-worker"))]
pub fn initialize(device: Device, _gpu_library: Option<&Path>) -> Result<bool> {
    ensure!(
        !matches!(device, Device::Gpu),
        "requested GPU could not be enabled: no CUDA worker"
    );
    Ok(false)
}

#[cfg(feature = "cuda-worker")]
pub fn initialize(device: Device, gpu_library: Option<&Path>) -> Result<bool> {
    if !gpu_requested(device, gpu_library) {
        return Ok(false);
    }

    let configured = std::env::var_os("ONESHOTSCAN_GPU_LIBRARY");
    let library = gpu_library.or(configured.as_deref().map(Path::new));

    let path = library.unwrap_or(Path::new("libonnxruntime.so"));
    match enable_cuda(path) {
        Ok(()) => Ok(true),
        Err(error) if matches!(device, Device::Auto) => {
            eprintln!("GPU unavailable; using CPU ({error:#})");
            Ok(false)
        }
        Err(error) => Err(error).context("requested GPU could not be enabled"),
    }
}

#[cfg(feature = "cuda-worker")]
fn enable_cuda(path: &Path) -> Result<()> {
    static CUDA_RUNTIME: OnceLock<Library> = OnceLock::new();

    // Opening a trusted system library is only necessary in GPU mode.
    let library =
        unsafe { Library::new(path) }.with_context(|| format!("loading {}", path.display()))?;
    let api = cuda_api(&library)?;

    // Pin the provider before installing its copied table of function pointers.
    ensure!(
        CUDA_RUNTIME.set(library).is_ok(),
        "GPU library already initialized"
    );
    ensure!(ort::set_api(api), "ONNX Runtime already initialized");
    Ok(())
}

#[cfg(feature = "cuda-worker")]
fn cuda_api(library: &Library) -> Result<OrtApi> {
    // These functions and the status lifetime follow the pinned ort-sys ABI.
    unsafe {
        type GetApiBase = unsafe extern "system" fn() -> *const OrtApiBase;
        let getter = library.get::<GetApiBase>(b"OrtGetApiBase\0")?;
        let base = getter()
            .as_ref()
            .context("ONNX Runtime returned no API base")?;
        let api = (base.GetApi)(ORT_API_VERSION)
            .as_ref()
            .context("CUDA ONNX Runtime is incompatible; need ONNX Runtime 1.22+")?;

        let mut items = std::ptr::null_mut();
        let mut count = 0;
        let status = (api.GetAvailableProviders)(&mut items, &mut count);
        if !status.0.is_null() {
            (api.ReleaseStatus)(status.0);
            anyhow::bail!("could not query ONNX Runtime providers");
        }

        let cuda = !items.is_null()
            && count > 0
            && std::slice::from_raw_parts(items, count as usize)
                .iter()
                .any(|&value| {
                    !value.is_null() && CStr::from_ptr(value).to_bytes() == b"CUDAExecutionProvider"
                });
        let status = (api.ReleaseAvailableProviders)(items, count);
        if !status.0.is_null() {
            (api.ReleaseStatus)(status.0);
        }

        ensure!(cuda, "runtime has no CUDA execution provider");
        Ok(*api)
    }
}
