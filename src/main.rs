mod boundary_geometry;
mod crease_geometry;
mod device;
mod edge_cleanup;
mod geometry;
mod illumination;
mod models;
mod pdf;
mod print_panel;
mod progress;
mod raster;
mod rule_geometry;
mod structure_geometry;
mod text_geometry;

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
    device::Device,
    geometry::Grid,
    progress::{ScanProgress, ScanStep},
    raster::{Bilinear, Rgb, Xy, unit_position},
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
#[command(version = option_env!("ONESHOTSCAN_BUILD_ID").unwrap_or("development build"), about)]
struct Args {
    /// Original document photograph (single EXIF-oriented RGB image).
    #[arg(value_name = "IMAGE")]
    image: PathBuf,

    /// Output path (default: <image stem>.scan.pdf beside the input).
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Write a lossless corrected PNG instead of PDF.
    #[arg(long)]
    raw_output: bool,

    /// JPEG quality in the PDF (1–100).
    #[arg(long, default_value_t = 88, value_parser = clap::value_parser!(u8).range(1..=100))]
    jpeg_quality: u8,

    /// Also write the PNGs, masks, illumination field and metadata here.
    #[arg(long)]
    artifacts: Option<PathBuf>,

    /// Replace an existing output (never the input image).
    #[arg(long)]
    overwrite: bool,

    /// Resolution for PDF placement, without resampling the scan.
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u16).range(36..=2400))]
    dpi: u16,

    /// Use an external pair of ONNX models instead of the embedded pair.
    #[arg(long)]
    models: Option<PathBuf>,

    /// Select automatic, CPU-only, or required CUDA inference.
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,

    /// Path to an installed CUDA ONNX Runtime library, if needed.
    #[arg(long)]
    gpu_library: Option<PathBuf>,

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
    inference_device: &'static str,
    source_hw: [usize; 2],
    output_hw: [usize; 2],
    grid_hw: [usize; 2],
    grid_alignment: &'static str,
    rotation_ccw: usize,
    localization_rescue_used: bool,
    text_refinement_used: bool,
    structure_refinement_used: bool,
    boundary_refinement_used: bool,
    crease_refinement_used: bool,
    minimum_cell_jacobian: f64,
    valid_pixels: usize,
    lighting_support_pixels: usize,
    cleaned_edge_pixels: usize,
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

fn run(mut args: Args) -> Result<()> {
    let worker = device::worker_mode();
    ensure!(
        !cfg!(feature = "cuda-worker") || worker,
        "invoke the standalone oneshotscan executable, not its CUDA worker"
    );

    if worker {
        args.device = Device::Gpu;
        args.models = args.models.or_else(device::worker_models);
        args.output = Some(device::worker_output().context("missing CUDA worker staging path")?);
        args.artifacts = device::worker_artifacts();
        args.overwrite = false;
    }

    let output = match args.output {
        Some(ref output) => output.clone(),
        None => default_output(&args.image, args.raw_output)?,
    };

    check_output(&args.image, &output, args.overwrite)?;
    if let Some(directory) = &args.artifacts {
        ensure!(
            directory != &output,
            "scan output and diagnostic directory must differ"
        );
        check_output(&args.image, directory, false)?;
    }

    let mut progress = ScanProgress::new(worker);
    progress.update(ScanStep::Start);
    if !worker
        && device::delegate(
            args.device,
            args.gpu_library.as_deref(),
            args.models.as_deref(),
            &output,
            args.artifacts.as_deref(),
            args.overwrite,
            &mut progress,
        )?
    {
        return Ok(());
    }

    core::set_num_threads(i32::from(args.threads))?;
    let photo = raster::read_photo(&args.image)
        .with_context(|| format!("could not decode {}", args.image.display()))?;
    let turns = args.rotate as usize;
    let oriented = raster::rotate(&photo, turns)?;

    let oriented_float = float_rgb(&oriented)?;
    let infer = |gpu, progress: &mut ScanProgress| -> Result<_> {
        progress.update(ScanStep::Load);
        let mut models =
            models::Models::load(args.models.as_deref(), usize::from(args.threads), gpu)?;

        progress.update(ScanStep::Mask);
        let mask = models.predict_mask(&oriented)?;

        progress.update(ScanStep::Grid);
        let prediction = geometry::localized(&mut models, &oriented_float, &mask)?;
        Ok((mask, prediction))
    };

    let mut gpu = match device::initialize(args.device, args.gpu_library.as_deref()) {
        Err(error) if worker => device::worker_failure(error),
        result => result?,
    };
    let (mask, prediction) = match infer(gpu, &mut progress) {
        Err(error) if worker => device::worker_failure(error),
        Err(error) if gpu && matches!(args.device, Device::Auto) => {
            progress.end_line();
            eprintln!("GPU scan failed; retrying on CPU ({error:#})");
            gpu = false;
            infer(false, &mut progress)?
        }
        result => result?,
    };

    drop(oriented_float);
    drop(oriented);

    progress.update(ScanStep::Refine);
    let (grid, source_mask) = geometry::source_coordinates(prediction.grid, &photo, &mask, turns)?;
    grid.validate()?;
    let (width, height) = grid.output_size(args.long_edge as usize)?;
    ensure!(
        width.min(height) >= 5,
        "increase --long-edge so both output sides are at least 5 pixels"
    );

    let source = float_rgb(&photo)?;
    let (grid, mut text_refinement_used, structure_refinement_used) =
        match text_geometry::refine(&grid, &source, width, height)? {
            Some(text_geometry::Refinement::Text(refined)) => (refined, true, false),
            Some(text_geometry::Refinement::Structure { grid, text_used }) => {
                (grid, text_used, true)
            }
            None => (grid, false, false),
        };
    let boundary = boundary_geometry::refine(&grid, &source)?;
    let mut boundary_refinement_used = boundary.is_some();
    let (grid, visible_edges) = boundary.map_or(
        (grid, boundary_geometry::VisibleEdges::default()),
        |boundary| (boundary.grid, boundary.visible),
    );
    let crease = crease_geometry::refine(&grid, &source, width, height)?;
    let crease_refinement_used = crease.is_some();
    let grid = match crease {
        Some(grid) => grid,
        None if structure_refinement_used => {
            if let Some(grid) = rule_geometry::residual::refine(&grid, &source, width, height)? {
                let margin = boundary_geometry::recover_margins(&grid, &source)?;
                boundary_refinement_used |= margin.is_some();
                let mut grid = margin.unwrap_or(grid);
                text_refinement_used |=
                    text_geometry::refine_outer_text(&mut grid, &source, width, height)?;
                rule_geometry::residual::refine_header(grid, &source, width, height)?
            } else {
                grid
            }
        }
        None => grid,
    };
    let jacobian = grid.validate()?;

    progress.update(ScanStep::Render);
    let raw = render(&grid, &source, &source_mask, width, height, visible_edges)?;

    progress.update(ScanStep::Relight);
    let mut correction = illumination::classical(
        &raw.image,
        &raw.paper,
        width,
        height,
        args.artifacts.is_some(),
        crease_refinement_used,
    )?;
    let backdrop = edge_cleanup::exterior(&grid, &source, &source_mask, width, height)?;
    let cleaned = edge_cleanup::clean(
        &raw.image,
        &raw.paper,
        &mut correction.image,
        &backdrop,
        width,
        height,
    );

    let written = if args.raw_output {
        pdf::publish(&output, args.overwrite, |file| {
            let png = raster::encode_rgb(
                ".png",
                height,
                width,
                &correction.image,
                &core::Vector::new(),
            )?;
            file.write_all(&png)?;
            Ok(())
        })
    } else {
        let options = pdf::PdfOptions {
            dpi: args.dpi,
            quality: args.jpeg_quality,
        };
        pdf::save(
            &output,
            width,
            height,
            options,
            &correction.image,
            args.overwrite,
        )
    };
    written.with_context(|| format!("writing {}", output.display()))?;
    progress.update(ScanStep::Done);
    if !worker {
        println!("{}", output.display());
    }

    let Some(artifacts) = args.artifacts else {
        return Ok(());
    };
    let gain = correction
        .gain
        .as_ref()
        .context("missing diagnostic illumination gain")?;
    let receipt = Receipt {
        schema: 1,
        geometry: "localized-uvdoc",
        light: "classical",
        inference_device: if gpu { "cuda" } else { "cpu" },
        source_hw: [photo.rows() as usize, photo.cols() as usize],
        output_hw: [height, width],
        grid_hw: [grid.height, grid.width],
        grid_alignment: "endpoints",
        rotation_ccw: 90 * turns,
        localization_rescue_used: prediction.rescue_used,
        text_refinement_used,
        structure_refinement_used,
        boundary_refinement_used,
        crease_refinement_used,
        minimum_cell_jacobian: jacobian,
        valid_pixels: raw.valid.iter().filter(|&&v| v).count(),
        lighting_support_pixels: raw.paper.iter().filter(|&&v| v).count(),
        cleaned_edge_pixels: cleaned.iter().filter(|&&v| v).count(),
        paper_seed_pixels: correction.paper.iter().filter(|&&v| v).count(),
        illumination_units: "dimensionless linear RGB effective transmission, reciprocal applied gain",
    };

    fs::create_dir(&artifacts).with_context(|| format!("creating {}", artifacts.display()))?;
    let path = |name: &str| artifacts.join(name);
    raster::write_rgb(&path("corrected.png"), height, width, &correction.image)?;
    raster::write_rgb(&path("scan.png"), height, width, &raw.image)?;
    raster::write_mask(&path("valid.png"), height, width, &raw.valid)?;
    raster::write_mask(&path("lighting-support.png"), height, width, &raw.paper)?;
    raster::write_mask(&path("edge-cleanup.png"), height, width, &cleaned)?;
    write_npy(
        &path("illumination.npy"),
        "<f4",
        (height, width, 3),
        gain.iter().flatten().map(|&v| (1.0_f32 / v).to_le_bytes()),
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

fn default_output(input: &Path, png: bool) -> Result<PathBuf> {
    let mut name = input
        .file_stem()
        .context("input path has no filename")?
        .to_os_string();
    name.push(if png { ".scan.png" } else { ".scan.pdf" });
    Ok(input.with_file_name(name))
}

fn check_output(input: &Path, output: &Path, overwrite: bool) -> Result<()> {
    match fs::symlink_metadata(output) {
        Ok(meta) => {
            ensure!(
                overwrite && meta.is_file(),
                "output already exists: {}",
                output.display()
            );
            ensure!(
                fs::canonicalize(output)? != fs::canonicalize(input)?,
                "cannot overwrite the input image"
            );
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

fn float_rgb(photo: &Mat) -> Result<Mat> {
    let mut result = Mat::default();
    photo.convert_to(&mut result, core::CV_32FC3, 1.0 / 255.0, 0.0)?;
    Ok(result)
}

fn render(
    grid: &Grid,
    source: &Mat,
    mask: &Mat,
    width: usize,
    height: usize,
    visible_edges: boundary_geometry::VisibleEdges,
) -> Result<Raw> {
    let photo = RenderSource {
        width: source.cols() as usize,
        height: source.rows() as usize,
        pixels: source.data_typed::<Vec3f>()?,
        mask: mask.data_typed::<u8>()?,
    };
    let mut raw = Raw {
        image: Vec::with_capacity(width * height),
        valid: Vec::with_capacity(width * height),
        paper: Vec::with_capacity(width * height),
    };

    for y in 0..height {
        let v = unit_position(y, height);
        for x in 0..width {
            let u = unit_position(x, width);
            let (position, steps) = grid.footprint(u, v, width, height);
            let taps = photo.taps(position);
            let inside = taps.inside;
            let paper = photo.paper_at(&taps);

            let rgb = if paper {
                photo
                    .filtered(position, steps)
                    .unwrap_or_else(|| photo.rgb_at(&taps))
            } else if inside {
                photo.rgb_at(&taps)
            } else {
                [1.0; 3]
            };

            raw.image.push(rgb);
            raw.valid.push(inside);
            raw.paper
                .push(paper || inside && visible_edges.contains(u, v));
        }
    }
    Ok(raw)
}

struct RenderSource<'a> {
    width: usize,
    height: usize,
    pixels: &'a [Vec3f],
    mask: &'a [u8],
}

impl RenderSource<'_> {
    fn taps(&self, xy: Xy) -> Bilinear {
        Bilinear::at(xy, self.width, self.height)
    }

    fn rgb_at(&self, taps: &Bilinear) -> Rgb {
        std::array::from_fn(|c| taps.sample(|i| f64::from(self.pixels[i][c])) as f32)
    }

    fn paper_at(&self, taps: &Bilinear) -> bool {
        // The paper projection is separate from geometric/photo validity.
        taps.inside && taps.sample(|i| f64::from(f32::from(self.mask[i]) / 255.0)) >= 0.95
    }

    fn filtered(&self, position: Xy, [dx, dy]: [Xy; 2]) -> Option<Rgb> {
        let (nx, spread_x) = footprint_samples(dx);
        let (ny, spread_y) = footprint_samples(dy);
        if nx == 1 && ny == 1 {
            return None;
        }

        let offset = |index, count, spread| ((index as f64 + 0.5) / count as f64 - 0.5) * spread;
        let mut sum = [0.0; 3];
        for y in 0..ny {
            let t = offset(y, ny, spread_y);
            for x in 0..nx {
                let s = offset(x, nx, spread_x);
                let taps = self.taps(std::array::from_fn(|c| position[c] + s * dx[c] + t * dy[c]));

                // Preserve the center sample when the footprint crosses the detected
                // paper or photo edge. Do not mix in desk, other sheets, or white fill.
                if !self.paper_at(&taps) {
                    return None;
                }

                for (sum, value) in sum.iter_mut().zip(self.rgb_at(&taps)) {
                    *sum += value;
                }
            }
        }

        Some(sum.map(|value| value / (nx * ny) as f32))
    }
}

fn footprint_samples([x, y]: Xy) -> (usize, f64) {
    let length_squared = x * x + y * y;
    if length_squared <= 1.0 + 1e-6 {
        return (1, 0.0);
    }

    let length = length_squared.sqrt();
    // Fade in the footprint just above 1:1. Cap the work for extreme reductions.
    (
        ((length - 1e-6).ceil() as usize).clamp(2, 6),
        (2.0 * (length - 1.0)).min(1.0),
    )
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
    fn renderer_averages_fine_print_without_phase_aliasing() -> Result<()> {
        // Alternating one-pixel lines become solid black or white if every
        // second source pixel is sampled at its center.
        let pixels: Vec<_> = (0..5)
            .flat_map(|_| (0..17).map(|x| Vec3f::from([(x % 2) as f32; 3])))
            .collect();
        let source = Mat::new_rows_cols_with_data(5, 17, &pixels)?.try_clone()?;
        let mask = Mat::new_rows_cols_with_data(5, 17, &[255u8; 85])?.try_clone()?;

        for start in [2.0, 3.0] {
            let end = start + 10.0;
            let grid = Grid {
                width: 2,
                height: 2,
                points: vec![[start, 0.0], [end, 0.0], [start, 4.0], [end, 4.0]],
            };

            let reduced = render(
                &grid,
                &source,
                &mask,
                6,
                5,
                boundary_geometry::VisibleEdges::default(),
            )?;
            assert!(reduced.image.iter().all(|&rgb| rgb == [0.5; 3]));
            assert!(reduced.paper.iter().all(|&paper| paper));

            let full = render(
                &grid,
                &source,
                &mask,
                11,
                5,
                boundary_geometry::VisibleEdges::default(),
            )?;
            let start = start as usize;
            assert_eq!(full.image[0], pixels[start].0);
            assert_eq!(full.image[1], pixels[start + 1].0);
        }

        Ok(())
    }

    #[test]
    fn renderer_does_not_filter_across_the_paper_boundary() -> Result<()> {
        let pixels = [0.0, 1.0, 0.2, 1.0, 1.0, 1.0, 1.0].map(|v| Vec3f::from([v; 3]));
        let source_pixels = pixels.repeat(5);
        let mask_pixels = [0u8, 255, 255, 255, 255, 255, 255].repeat(5);
        let source = Mat::new_rows_cols_with_data(5, 7, &source_pixels)?.try_clone()?;
        let mask = Mat::new_rows_cols_with_data(5, 7, &mask_pixels)?.try_clone()?;
        let grid = Grid {
            width: 2,
            height: 2,
            points: vec![[1.0, 0.0], [5.0, 0.0], [1.0, 4.0], [5.0, 4.0]],
        };

        let raw = render(
            &grid,
            &source,
            &mask,
            3,
            5,
            boundary_geometry::VisibleEdges::default(),
        )?;
        assert!(raw.paper.iter().all(|&paper| paper));
        assert_eq!(raw.image[0], [1.0; 3]);
        assert_eq!(raw.image[1], [0.8; 3]);

        Ok(())
    }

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

        let raw = render(
            &grid,
            &source,
            &mask,
            5,
            2,
            boundary_geometry::VisibleEdges::default(),
        )?;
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
