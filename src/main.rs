mod geometry;
mod illumination;
mod models;
mod raster;

use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use opencv::{
    core::{self, Mat, Vec3f},
    prelude::*,
};
use serde::Serialize;

use crate::{
    geometry::Grid,
    raster::{Bilinear, Rgb, unit_position},
};

#[derive(Clone, Copy, ValueEnum)]
enum Rotation {
    #[value(name = "0")]
    Zero,
    #[value(name = "90")]
    Quarter,
    #[value(name = "180")]
    Half,
    #[value(name = "270")]
    ThreeQuarters,
}

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Original document photograph (single EXIF-oriented RGB image).
    #[arg(long)]
    image: PathBuf,

    /// Create a new directory for the corrected scan and diagnostics.
    #[arg(long)]
    output: PathBuf,

    /// Directory containing uvdoc.onnx and mbd.onnx.
    #[arg(long, default_value = "models")]
    models: PathBuf,

    /// Path to the ONNX Runtime shared library (1.22 or newer in the 1.x series).
    #[arg(long)]
    ort_library: PathBuf,

    /// Counterclockwise reading-orientation adjustment after EXIF orientation.
    #[arg(long, value_enum, default_value = "0")]
    rotate: Rotation,

    /// Number of pixels along the long output edge.
    #[arg(long, default_value_t = 2400, value_parser = clap::value_parser!(u32).range(32..=8192))]
    long_edge: u32,

    /// Number of CPU threads used by inference and image processing.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u16).range(1..=256))]
    threads: u16,
}

#[derive(Serialize)]
struct Receipt {
    schema: u32,
    geometry: &'static str,
    light: &'static str,
    source_hw: [usize; 2],
    output_hw: [usize; 2],
    grid_hw: [usize; 2],
    grid_alignment: &'static str,
    rotation_ccw: usize,
    localization_rescue_used: bool,
    minimum_cell_jacobian: f64,
    valid_pixels: usize,
    lighting_support_pixels: usize,
    paper_seed_pixels: usize,
    illumination_units: &'static str,
}

struct Raw {
    image: Vec<Rgb>,
    valid: Vec<bool>,
    paper: Vec<bool>,
}

fn main() -> Result<()> {
    run(Args::parse())
}

fn run(args: Args) -> Result<()> {
    match fs::symlink_metadata(&args.output) {
        Ok(_) => anyhow::bail!("output already exists: {}", args.output.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }

    core::set_num_threads(i32::from(args.threads))?;
    let photo = raster::read_photo(&args.image)
        .with_context(|| format!("could not decode {}", args.image.display()))?;
    let turns = args.rotate as usize;
    let oriented = raster::rotate(&photo, turns)?;

    let mut models =
        models::Models::load(&args.models, usize::from(args.threads), &args.ort_library)?;
    let mask = models.predict_mask(&oriented)?;
    let prediction = geometry::localized(&mut models, &float_rgb(&oriented)?, &mask)?;
    drop(models);
    drop(oriented);

    let (grid, source_mask) = geometry::source_coordinates(prediction.grid, &photo, &mask, turns)?;
    let jacobian = grid.validate()?;
    let (width, height) = grid.output_size(args.long_edge as usize)?;
    ensure!(
        width.min(height) >= 5,
        "increase --long-edge so both output sides are at least 5 pixels"
    );

    let raw = render(&grid, &float_rgb(&photo)?, &source_mask, width, height)?;
    let correction = illumination::classical(&raw.image, &raw.paper, width, height)?;
    let receipt = Receipt {
        schema: 1,
        geometry: "localized-uvdoc",
        light: "classical",
        source_hw: [photo.rows() as usize, photo.cols() as usize],
        output_hw: [height, width],
        grid_hw: [grid.height, grid.width],
        grid_alignment: "endpoints",
        rotation_ccw: 90 * turns,
        localization_rescue_used: prediction.rescue_used,
        minimum_cell_jacobian: jacobian,
        valid_pixels: raw.valid.iter().filter(|&&v| v).count(),
        lighting_support_pixels: raw.paper.iter().filter(|&&v| v).count(),
        paper_seed_pixels: correction.paper.iter().filter(|&&v| v).count(),
        illumination_units: "dimensionless linear RGB effective transmission, reciprocal applied gain",
    };

    fs::create_dir(&args.output).with_context(|| format!("creating {}", args.output.display()))?;
    let path = |name: &str| args.output.join(name);
    raster::write_rgb(&path("corrected.png"), height, width, &correction.image)?;
    raster::write_rgb(&path("scan.png"), height, width, &raw.image)?;
    raster::write_mask(&path("valid.png"), height, width, &raw.valid)?;
    raster::write_mask(&path("lighting-support.png"), height, width, &raw.paper)?;
    write_npy(
        &path("illumination.npy"),
        "<f4",
        (height, width, 3),
        correction
            .gain
            .iter()
            .flatten()
            .map(|&v| (1.0_f32 / v).to_le_bytes()),
    )?;
    write_npy(
        &path("backward-map.npy"),
        "<f8",
        (grid.height, grid.width, 2),
        grid.points.iter().flatten().map(|v| v.to_le_bytes()),
    )?;
    fs::write(
        path("pipeline.json"),
        serde_json::to_string_pretty(&receipt)? + "\n",
    )?;
    Ok(())
}

fn float_rgb(photo: &Mat) -> Result<Mat> {
    let mut result = Mat::default();
    photo.convert_to(&mut result, core::CV_32FC3, 1.0 / 255.0, 0.0)?;
    Ok(result)
}

fn render(grid: &Grid, source: &Mat, mask: &Mat, width: usize, height: usize) -> Result<Raw> {
    let (w, h) = (source.cols() as usize, source.rows() as usize);
    let pixels = source.data_typed::<Vec3f>()?;
    let mask = mask.data_typed::<u8>()?;
    let mut raw = Raw {
        image: Vec::with_capacity(width * height),
        valid: Vec::with_capacity(width * height),
        paper: Vec::with_capacity(width * height),
    };

    for y in 0..height {
        let v = unit_position(y, height);
        for x in 0..width {
            let u = unit_position(x, width);
            let taps = Bilinear::at(grid.sample(u, v), w, h);
            let inside = taps.inside;

            let rgb = if inside {
                std::array::from_fn(|c| taps.sample(|i| f64::from(pixels[i][c])) as f32)
            } else {
                [1.0; 3]
            };
            // The paper projection is separate from geometric/photo validity.
            let paper = inside && taps.sample(|i| f64::from(f32::from(mask[i]) / 255.0)) >= 0.95;

            raw.image.push(rgb);
            raw.valid.push(inside);
            raw.paper.push(paper);
        }
    }
    Ok(raw)
}

fn write_npy<const N: usize>(
    path: &Path,
    dtype: &str,
    shape: (usize, usize, usize),
    data: impl IntoIterator<Item = [u8; N]>,
) -> Result<()> {
    let mut file = BufWriter::new(fs::File::create(path)?);
    let mut header =
        format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape:?}, }}");
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');

    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for value in data {
        file.write_all(&value)?;
    }
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renderer_separates_photo_validity_from_paper_support() -> Result<()> {
        let pixels = [
            [0.0, 0.25, 0.50],
            [0.50, 0.75, 1.0],
            [0.5, 0.25, 0.0],
            [1.0, 0.75, 0.50],
        ]
        .map(Vec3f::from);
        let source = Mat::new_rows_cols_with_data(2, 2, &pixels)?.try_clone()?;
        let mask = Mat::new_rows_cols_with_data(2, 2, &[255u8, 255, 255, 0])?.try_clone()?;
        let grid = Grid {
            width: 2,
            height: 2,
            points: vec![[-1.0, 0.0], [1.0, 0.0], [-1.0, 1.0], [1.0, 1.0]],
        };

        let raw = render(&grid, &source, &mask, 5, 2)?;
        assert_eq!(
            raw.valid,
            [
                false, false, true, true, true, false, false, true, true, true
            ]
        );
        assert_eq!(
            raw.paper,
            [
                false, false, true, true, true, false, false, true, false, false
            ]
        );
        assert_eq!(raw.image[0], [1.0; 3]);
        assert_eq!(raw.image[3], [0.25, 0.50, 0.75]);
        assert_eq!(raw.image[9], pixels[3].0);
        Ok(())
    }
}
