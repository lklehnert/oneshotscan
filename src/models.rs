use std::path::Path;

use crate::inference::Network;
use anyhow::Result;
use opencv::{
    core::{self, Mat, Point, Size, Vec3b, Vec3f, VecN},
    imgproc,
    prelude::*,
};

use crate::geometry::Grid;

pub const GRID_WIDTH: usize = 488;
pub const GRID_HEIGHT: usize = 712;
pub(crate) const MASK_EDGE: usize = 448;

#[cfg(all(target_os = "android", feature = "android-vulkan"))]
mod vulkan;

pub struct GridModel {
    grid: GridBackend,
}

enum GridBackend {
    Onnx(Network),
    #[cfg(all(target_os = "android", feature = "android-vulkan"))]
    Vulkan(vulkan::Model),
}

impl GridModel {
    pub fn uses_vulkan(&self) -> bool {
        match self.grid {
            GridBackend::Onnx(_) => false,
            #[cfg(all(target_os = "android", feature = "android-vulkan"))]
            GridBackend::Vulkan(_) => true,
        }
    }

    pub fn prepare(
        models: Option<&Path>,
        threads: usize,
        gpu: bool,
        photo: &Mat,
    ) -> Result<(Mat, Self)> {
        let path = models.map(|dir| dir.join("mbd.onnx"));
        let mask = || predict_mask("mbd.onnx", path.as_deref(), threads, gpu, photo);

        // Compile Vulkan pipelines during CPU segmentation. Don't allocate
        // the fallback ONNX session until the much larger mask session drops.
        #[cfg(all(target_os = "android", feature = "android-vulkan"))]
        if let Some(dir) = models {
            let (mask, accelerated) = std::thread::scope(|scope| {
                let task = scope.spawn(mask);
                let grid = vulkan::Model::open(dir, threads);
                (task.join().expect("mask worker panicked"), grid)
            });
            let mask = mask?;
            let grid = match accelerated {
                Some(model) => Self {
                    grid: GridBackend::Vulkan(model),
                },
                None => Self::onnx(models, threads, gpu)?,
            };
            return Ok((mask, grid));
        }
        Ok((mask()?, Self::onnx(models, threads, gpu)?))
    }

    fn onnx(models: Option<&Path>, threads: usize, gpu: bool) -> Result<Self> {
        let path = models.map(|dir| dir.join("uvdoc.onnx"));
        Ok(Self {
            grid: GridBackend::Onnx(Network::load("uvdoc.onnx", path.as_deref(), threads, gpu)?),
        })
    }

    fn predict(&mut self, input: Vec<f32>) -> Result<Vec<f32>> {
        match &mut self.grid {
            GridBackend::Onnx(net) => net.predict(
                input,
                [1, 3, GRID_HEIGHT, GRID_WIDTH],
                "grid",
                [1, 2, 45, 31],
            ),
            #[cfg(all(target_os = "android", feature = "android-vulkan"))]
            GridBackend::Vulkan(model) => {
                if let Some(grid) = model.predict(&input) {
                    return Ok(grid);
                }
                // Retry this view and all remaining views with the original ONNX model.
                *self = Self::onnx(Some(&model.directory), model.threads, false)?;
                self.predict(input)
            }
        }
    }

    pub fn predict_grid(
        &mut self,
        rgb: &(impl MatTraitConst + core::ToInputArray),
    ) -> Result<Grid> {
        let (height, width) = (rgb.rows() as usize, rgb.cols() as usize);
        let mut resized = Mat::default();
        imgproc::resize(
            rgb,
            &mut resized,
            Size::new(GRID_WIDTH as i32, GRID_HEIGHT as i32),
            0.0,
            0.0,
            imgproc::INTER_LINEAR,
        )?;
        let input = planar(resized.data_typed::<Vec3f>()?, |value| value);

        let data = self.predict(input)?;
        let (xs, ys) = data.split_at(data.len() / 2);
        let points = xs
            .iter()
            .zip(ys)
            .map(|(&x, &y)| {
                [
                    (f64::from(x) + 1.0) * (width - 1) as f64 / 2.0,
                    (f64::from(y) + 1.0) * (height - 1) as f64 / 2.0,
                ]
            })
            .collect();

        Ok(Grid {
            width: 31,
            height: 45,
            points,
        })
    }
}

/// The mask runs once per proposal. Drop its weights and scratch space before
/// allocating the full floating-point photograph and the UVDoc session.
pub(crate) fn predict_mask(
    name: &'static str,
    path: Option<&Path>,
    threads: usize,
    gpu: bool,
    rgb8: &Mat,
) -> Result<Mat> {
    let infer = || -> Result<Vec<f32>> {
        #[cfg(all(target_os = "android", feature = "camera"))]
        if name == "mbd.onnx"
            && !gpu
            && let Some(mut network) = path.and_then(crate::camera::take_mask)
            && let Ok(data) = paper_probabilities(&mut network, rgb8)
        {
            return Ok(data);
        }
        paper_probabilities(&mut Network::load(name, path, threads, gpu)?, rgb8)
    };
    let data = infer()?;
    let (height, width) = (rgb8.rows() as usize, rgb8.cols() as usize);
    // Torch's nearest resize uses floor(output_index * float32 scale).
    // NumPy's float-to-byte cast truncates, then wraps negatives. Quantize
    // each prediction only once, before replicating it over the photograph.
    let bytes: Vec<_> = data.iter().map(|&v| (v * 255.0) as i32 as u8).collect();
    let scale_y = MASK_EDGE as f32 / height as f32;
    let scale_x = MASK_EDGE as f32 / width as f32;
    let xs: Vec<_> = (0..width)
        .map(|x| ((x as f32 * scale_x) as usize).min(MASK_EDGE - 1))
        .collect();
    let mut quantified = vec![0; height * width];
    let mut last = None;
    for y in 0..height {
        let ys = ((y as f32 * scale_y) as usize).min(MASK_EDGE - 1);
        let (before, current) = quantified.split_at_mut(y * width);
        let row = &mut current[..width];
        if last == Some(ys) {
            row.copy_from_slice(&before[before.len() - width..]);
        } else {
            for (v, &x) in row.iter_mut().zip(&xs) {
                *v = bytes[ys * MASK_EDGE + x];
            }
            last = Some(ys);
        }
    }

    let mask = Mat::new_rows_cols_with_data(rgb8.rows(), rgb8.cols(), &quantified)?;
    let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(3, 3))?;
    let mut closed = Mat::default();
    imgproc::morphology_ex(
        &mask,
        &mut closed,
        imgproc::MORPH_CLOSE,
        &kernel,
        Point::new(-1, -1),
        3,
        core::BORDER_CONSTANT,
        imgproc::morphology_default_border_value()?,
    )?;

    for v in closed.data_typed_mut::<u8>()? {
        *v = match *v {
            0..=99 => 0,
            100 => 100,
            _ => 255,
        };
    }
    Ok(closed)
}

pub(crate) fn paper_probabilities(network: &mut Network, rgb8: &Mat) -> Result<Vec<f32>> {
    let size = Size::new(MASK_EDGE as i32, MASK_EDGE as i32);
    let mut resized = Mat::default();
    imgproc::resize(rgb8, &mut resized, size, 0.0, 0.0, imgproc::INTER_LINEAR)?;

    let mut analysis = Mat::default();
    imgproc::gaussian_blur_def(&resized, &mut analysis, Size::new(15, 15), 0.0)?;
    let input = planar(analysis.data_typed::<Vec3b>()?, |value| {
        f32::from(value) / 255.0
    });

    network.predict(
        input,
        [1, 3, MASK_EDGE, MASK_EDGE],
        "paper",
        [1, 1, MASK_EDGE, MASK_EDGE],
    )
}

#[cfg(feature = "embedded-models")]
include!(concat!(env!("OUT_DIR"), "/model_symbols.rs"));

#[cfg(feature = "embedded-models")]
pub(crate) fn embedded(file: &str) -> Result<&'static [u8]> {
    // build.rs generates matching declarations and immutable ELF data symbols.
    Ok(match file {
        "uvdoc.onnx" => unsafe { &ONESHOTSCAN_GRID },
        "mbd.onnx" => unsafe { &ONESHOTSCAN_PAPER },
        _ => anyhow::bail!("unknown model {file}"),
    })
}

#[cfg(feature = "embedded-cuda-worker")]
pub(crate) fn worker_image() -> &'static [u8] {
    // This immutable ELF symbol is emitted and sized by build.rs.
    unsafe { &ONESHOTSCAN_WORKER }
}

#[cfg(not(any(feature = "embedded-models", target_os = "emscripten")))]
pub(crate) fn embedded(_file: &str) -> Result<&'static [u8]> {
    anyhow::bail!("this development build has no embedded models; pass --models or build with make")
}

fn planar<T: Copy>(pixels: &[VecN<T, 3>], convert: impl Fn(T) -> f32) -> Vec<f32> {
    (0..3)
        .flat_map(|c| pixels.iter().map(move |v| v.0[c]))
        .map(convert)
        .collect()
}
