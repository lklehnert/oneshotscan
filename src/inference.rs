//! The same NCHW tensors go to native ONNX Runtime or to ONNX Runtime Web.
use std::path::Path;

#[cfg(not(target_os = "emscripten"))]
use anyhow::Context;
use anyhow::{Result, ensure};
#[cfg(not(target_os = "emscripten"))]
use ort::{execution_providers::CUDAExecutionProvider, session::Session, value::Tensor};

pub(crate) struct Network {
    name: &'static str,
    #[cfg(not(target_os = "emscripten"))]
    session: Session,
}

impl Network {
    pub(crate) fn for_text(name: &'static str) -> Result<Self> {
        // The camera sets the CPU budget for this scan before geometry starts.
        #[cfg(target_os = "android")]
        let threads = opencv::core::get_num_threads().unwrap_or(1).clamp(1, 4) as usize;
        #[cfg(not(target_os = "android"))]
        let threads = 1;
        Self::load(name, None, threads, false)
    }

    // XNNPACK packs the FP32 convolution weights at session creation.
    // Only pay that cost on the preview worker. Cold scans and retries
    // use the ordinary ONNX session.
    #[cfg(all(target_os = "android", feature = "camera"))]
    pub(crate) fn prepare_mask(path: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "android-vulkan")]
        {
            use ort::execution_providers::xnnpack::XNNPACKExecutionProvider;
            let load = || -> Result<Session> {
                let xnn = XNNPACKExecutionProvider::default()
                    .with_intra_op_num_threads(threads.try_into()?)
                    .build()
                    .error_on_failure();
                Ok(Session::builder()?
                    .with_intra_op_spinning(false)?
                    .with_intra_threads(1)?
                    .with_execution_providers([xnn])?
                    .commit_from_file(path)?)
            };
            if let Ok(session) = load() {
                return Ok(Self {
                    name: "mbd.onnx",
                    session,
                });
            }
        }
        Self::load("mbd.onnx", Some(path), threads, false)
    }

    #[cfg(not(target_os = "emscripten"))]
    pub fn load(
        name: &'static str,
        path: Option<&Path>,
        threads: usize,
        gpu: bool,
    ) -> Result<Self> {
        let mut builder = Session::builder()?.with_intra_threads(threads)?;
        if gpu {
            let cuda = CUDAExecutionProvider::default()
                .with_tf32(false)
                .build()
                .error_on_failure();
            builder = builder.with_execution_providers([cuda])?;
        }
        let session = if let Some(path) = path {
            builder
                .commit_from_file(path)
                .with_context(|| format!("could not load {}", path.display()))?
        } else {
            let bytes: &[u8] = match name {
                "baselines.onnx" => include_bytes!("assets/baselines.onnx"),
                "print-tangent.onnx" => include_bytes!("assets/print-tangent.onnx"),
                #[cfg(any(
                    feature = "embedded-models",
                    feature = "cuda-worker",
                    feature = "camera"
                ))]
                "foreground-mask.onnx" => include_bytes!("assets/foreground-mask.onnx"),
                _ => crate::models::embedded(name)?,
            };
            builder
                .commit_from_memory(bytes)
                .with_context(|| format!("could not load embedded {name}"))?
        };
        Ok(Self { name, session })
    }

    #[cfg(target_os = "emscripten")]
    pub fn load(
        name: &'static str,
        path: Option<&Path>,
        threads: usize,
        gpu: bool,
    ) -> Result<Self> {
        ensure!(
            path.is_none() && threads == 1 && !gpu,
            "unsupported browser inference options"
        );
        Ok(Self { name })
    }

    pub fn predict(
        &mut self,
        input: Vec<f32>,
        shape: [usize; 4],
        output: &str,
        expected: [usize; 4],
    ) -> Result<Vec<f32>> {
        ensure!(
            shape.iter().product::<usize>() == input.len(),
            "invalid {output} input"
        );
        #[cfg(not(target_os = "emscripten"))]
        let values = {
            let tensor = Tensor::from_array((shape, input))?;
            let outputs = self.session.run(ort::inputs![tensor])?;
            let (dims, data) = outputs
                .get(output)
                .with_context(|| format!("{} output '{output}' is missing", self.name))?
                .try_extract_tensor::<f32>()?;
            ensure!(
                dims[..] == expected.map(|n| n as i64),
                "unexpected {output} shape {dims:?}"
            );
            data.to_vec()
        };
        #[cfg(target_os = "emscripten")]
        let values = {
            unsafe extern "C" {
                fn predict_onnx(
                    name: *const u8,
                    name_len: usize,
                    input: *const f32,
                    shape: *const usize,
                    output: *const u8,
                    output_len: usize,
                    values: *mut f32,
                    expected: *const usize,
                ) -> i32;
            }
            let mut values = vec![0.; expected.iter().product()];
            // JSPI suspends this call until the worker has checked the output
            // shape and copied its floats. All slices stay live for the call.
            let status = unsafe {
                predict_onnx(
                    self.name.as_ptr(),
                    self.name.len(),
                    input.as_ptr(),
                    shape.as_ptr(),
                    output.as_ptr(),
                    output.len(),
                    values.as_mut_ptr(),
                    expected.as_ptr(),
                )
            };
            ensure!(status == 0, "{} inference failed", self.name);
            values
        };
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite {output} prediction"
        );
        Ok(values)
    }
}
