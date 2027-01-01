use std::fs;
use std::path::Path;

use anyhow::{Result, ensure};
use opencv::{
    core::{self, Mat, Vec3b, Vector},
    imgcodecs::{self, IMREAD_COLOR},
    imgproc,
    prelude::*,
};

pub type Rgb = [f32; 3];
pub type Xy = [f64; 2];

/// Size of a horizontal band in pixels. Respect the configured CPU budget
/// and keep small images and the web worker on a single thread.
pub(crate) fn band_size(width: usize, height: usize) -> usize {
    if cfg!(target_os = "emscripten") || width * height < 65_536 {
        return width * height;
    }
    let threads = opencv::core::get_num_threads().unwrap_or(1).clamp(1, 8) as usize;
    height.div_ceil(threads) * width
}

pub(crate) fn parallel_bands<T: Send>(
    bands: impl Iterator<Item = T>,
    process: impl Fn(usize, T) + Sync,
) {
    let mut bands = bands.enumerate();
    let Some((_, first)) = bands.next() else {
        return;
    };
    std::thread::scope(|scope| {
        let process = &process;
        for (index, band) in bands {
            scope.spawn(move || process(index, band));
        }
        process(0, first);
    });
}

pub fn read_photo(path: &Path) -> Result<Mat> {
    // Decode the original, with EXIF display orientation applied by OpenCV.
    decode_photo(&fs::read(path)?)
}

pub(crate) fn decode_photo(bytes: &[u8]) -> Result<Mat> {
    let bgr = imgcodecs::imdecode(&Mat::from_slice(bytes)?, IMREAD_COLOR)?;
    ensure!(
        bgr.cols() >= 2 && bgr.rows() >= 2,
        "expected an image of at least 2 × 2 pixels"
    );

    let mut rgb = Mat::default();
    imgproc::cvt_color_def(&bgr, &mut rgb, imgproc::COLOR_BGR2RGB)?;
    Ok(rgb)
}

pub fn write_rgb(path: &Path, height: usize, width: usize, rgb: &[Rgb]) -> Result<()> {
    fs::write(
        path,
        encode_rgb(".png", height, width, rgb, &Vector::new())?,
    )?;
    Ok(())
}

pub fn encode_rgb(
    extension: &str,
    height: usize,
    width: usize,
    rgb: &[Rgb],
    parameters: &Vector<i32>,
) -> Result<Vec<u8>> {
    let bgr: Vec<_> = rgb
        .iter()
        .map(|&[r, g, b]| Vec3b::from([byte(b), byte(g), byte(r)]))
        .collect();
    let mat = Mat::new_rows_cols_with_data(height as i32, width as i32, &bgr)?;
    let mut bytes = Vector::new();
    ensure!(
        imgcodecs::imencode(extension, &mat, &mut bytes, parameters)?,
        "could not encode {extension}"
    );
    Ok(bytes.to_vec())
}

pub fn write_mask(path: &Path, height: usize, width: usize, mask: &[bool]) -> Result<()> {
    let mask: Vec<_> = mask.iter().map(|&v| if v { 255u8 } else { 0 }).collect();
    let mat = Mat::new_rows_cols_with_data(height as i32, width as i32, &mask)?;
    write_png(path, &mat)
}

fn write_png(path: &Path, mat: &impl core::ToInputArray) -> Result<()> {
    let mut bytes = Vector::new();
    ensure!(
        imgcodecs::imencode_def(".png", mat, &mut bytes)?,
        "PNG encoder failed"
    );
    fs::write(path, bytes.as_slice())?;
    Ok(())
}

fn byte(value: f32) -> u8 {
    (value * 255.0).round_ties_even() as u8
}

pub fn rotate(mat: &Mat, turns: usize) -> Result<Mat> {
    let code = match turns {
        0 => return Ok(mat.try_clone()?),
        1 => core::ROTATE_90_COUNTERCLOCKWISE,
        2 => core::ROTATE_180,
        3 => core::ROTATE_90_CLOCKWISE,
        _ => unreachable!("turns must be in 0..4"),
    };

    let mut result = Mat::default();
    core::rotate(mat, &mut result, code)?;
    Ok(result)
}

pub fn inverse_rotation([x, y]: Xy, width: usize, height: usize, turns: usize) -> Xy {
    let right = (width - 1) as f64;
    let bottom = (height - 1) as f64;
    match turns {
        0 => [x, y],
        1 => [right - y, x],
        2 => [right - x, bottom - y],
        3 => [y, bottom - x],
        _ => unreachable!("turns must be in 0..4"),
    }
}

pub fn unit_position(index: usize, size: usize) -> f64 {
    index as f64 / (size - 1) as f64
}

pub struct Bilinear {
    indices: [usize; 4],
    weights: [f64; 4],
    pub inside: bool,
}

impl Bilinear {
    #[inline]
    pub fn at([x, y]: Xy, width: usize, height: usize) -> Self {
        const EPSILON: f64 = 1e-5;

        let right = (width - 1) as f64;
        let bottom = (height - 1) as f64;
        let inside =
            (-EPSILON..=right + EPSILON).contains(&x) && (-EPSILON..=bottom + EPSILON).contains(&y);

        let x = x.clamp(0.0, right);
        let y = y.clamp(0.0, bottom);
        let left = x.floor() as usize;
        let top = y.floor() as usize;
        let right = (left + 1).min(width - 1);
        let bottom = (top + 1).min(height - 1);
        let dx = x - left as f64;
        let dy = y - top as f64;

        Self {
            indices: [
                top * width + left,
                top * width + right,
                bottom * width + left,
                bottom * width + right,
            ],
            weights: [
                (1.0 - dy) * (1.0 - dx),
                (1.0 - dy) * dx,
                dy * (1.0 - dx),
                dy * dx,
            ],
            inside,
        }
    }

    /// Copy the four neighbours into a compact buffer before a pointwise
    /// colour transform, keeping the interpolation weights unchanged.
    pub(crate) fn gather<T: Copy>(&mut self, source: &[T], target: &mut Vec<T>) {
        for index in &mut self.indices {
            let value = source[*index];
            *index = target.len();
            target.push(value);
        }
    }

    #[inline]
    pub fn sample(&self, get: impl Fn(usize) -> f64) -> f64 {
        (0..4).map(|i| self.weights[i] * get(self.indices[i])).sum()
    }

    /// Add a residual to the four grid nodes using the transpose of `sample`.
    pub(crate) fn scatter(&self, out: &mut [f64], residual: f64) {
        for (index, weight) in self.indices.into_iter().zip(self.weights) {
            out[index] += residual * weight;
        }
    }
}
