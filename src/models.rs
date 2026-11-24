use std::path::Path;

use anyhow::{Context, Result, ensure};
use opencv::{
    core::{self, Mat, Point, Size, Vec3b, Vec3f, VecN},
    imgproc,
    prelude::*,
};
use ort::{session::Session, value::Tensor};

use crate::geometry::Grid;

pub const GRID_WIDTH: usize = 488;
pub const GRID_HEIGHT: usize = 712;
const MASK_EDGE: usize = 448;

pub struct Models {
    grid: Session,
    mask: Session,
}

impl Models {
    pub fn load(models: &Path, threads: usize, runtime: &Path) -> Result<Self> {
        ensure!(
            runtime.is_file(),
            "ONNX Runtime library not found at {}",
            runtime.display()
        );
        ort::init_from(runtime.display().to_string()).commit()?;

        let load = |file: &str| -> Result<_> {
            let path = models.join(file);
            Session::builder()?
                .with_intra_threads(threads)?
                .commit_from_file(&path)
                .with_context(|| format!("could not load {}", path.display()))
        };

        Ok(Self {
            grid: load("uvdoc.onnx")?,
            mask: load("mbd.onnx")?,
        })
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

        let tensor = Tensor::from_array(([1, 3, GRID_HEIGHT, GRID_WIDTH], input))?;
        let outputs = self.grid.run(ort::inputs![tensor])?;
        let (shape, data) = outputs
            .get("grid")
            .context("UVDoc output 'grid' is missing")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            shape[..] == [1, 2, 45, 31],
            "unexpected UVDoc geometry shape {shape:?}"
        );
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "UVDoc output contained nonfinite coordinates"
        );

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

    pub fn predict_mask(&mut self, rgb8: &Mat) -> Result<Mat> {
        let size = Size::new(MASK_EDGE as i32, MASK_EDGE as i32);
        let mut resized = Mat::default();
        imgproc::resize(rgb8, &mut resized, size, 0.0, 0.0, imgproc::INTER_LINEAR)?;

        let mut analysis = Mat::default();
        imgproc::gaussian_blur_def(&resized, &mut analysis, Size::new(15, 15), 0.0)?;
        let input = planar(analysis.data_typed::<Vec3b>()?, |value| {
            f32::from(value) / 255.0
        });

        let tensor = Tensor::from_array(([1, 3, MASK_EDGE, MASK_EDGE], input))?;
        let outputs = self.mask.run(ort::inputs![tensor])?;
        let (shape, data) = outputs
            .get("paper")
            .context("MBD output 'paper' is missing")?
            .try_extract_tensor::<f32>()?;
        let edge = MASK_EDGE as i64;
        ensure!(
            shape[..] == [1, 1, edge, edge],
            "unexpected MBD mask shape {shape:?}"
        );
        ensure!(
            data.iter().all(|v| v.is_finite()),
            "MBD output contained nonfinite values"
        );

        let (height, width) = (rgb8.rows() as usize, rgb8.cols() as usize);
        let mut quantified = Vec::with_capacity(height * width);
        // Torch's nearest resize uses floor(output_index * float32 scale).
        let scale_y = MASK_EDGE as f32 / height as f32;
        let scale_x = MASK_EDGE as f32 / width as f32;
        for y in 0..height {
            let ys = ((y as f32 * scale_y) as usize).min(MASK_EDGE - 1);
            for x in 0..width {
                let xs = ((x as f32 * scale_x) as usize).min(MASK_EDGE - 1);
                // NumPy's float-to-byte cast truncates, then wraps negatives.
                quantified.push((data[ys * MASK_EDGE + xs] * 255.0) as i32 as u8);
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
}

fn planar<T: Copy>(pixels: &[VecN<T, 3>], convert: impl Fn(T) -> f32) -> Vec<f32> {
    (0..3)
        .flat_map(|c| pixels.iter().map(move |v| v.0[c]))
        .map(convert)
        .collect()
}
