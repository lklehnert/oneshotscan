mod boundary_geometry;
mod crease_geometry;
mod device;
mod edge_cleanup;
mod geometry;
mod illumination;
mod inference;
mod models;
mod ocr;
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

    /// Add searchable text with local Tesseract (for example --ocr=deu+eng).
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "eng", value_name = "LANG", conflicts_with = "raw_output")]
    ocr: Option<String>,

    /// JPEG quality in the PDF (1–100).
    #[arg(long, default_value_t = 88, value_parser = clap::value_parser!(u8).range(1..=100))]
    jpeg_quality: u8,

    /// Also write the PNGs, masks, illumination field and metadata here.
    #[arg(long)]
    artifacts: Option<PathBuf>,

    /// Also write the backward map after each geometry stage to the artifacts directory.
    #[arg(long, requires = "artifacts")]
    geometry_stages: bool,

    /// Read verified crease polylines in EXIF-oriented source pixels from a JSON file.
    #[arg(long)]
    fold_lines: Option<PathBuf>,

    /// Review machine-detected crease polylines against print geometry before applying them.
    #[arg(long, conflicts_with = "fold_lines")]
    detected_fold_lines: Option<PathBuf>,

    /// Replace an existing output (never the input image).
    #[arg(long)]
    overwrite: bool,

    /// Resolution for PDF placement, without resampling the scan.
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u16).range(36..=2400))]
    dpi: u16,

    /// Use an external pair of ONNX models instead of the embedded pair.
    #[arg(long)]
    models: Option<PathBuf>,

    /// Use this optional foreground mask for recovering a poorly framed sheet.
    #[arg(long)]
    foreground_mask: Option<PathBuf>,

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
    projected_hw: [usize; 2],
    grid_hw: [usize; 2],
    grid_alignment: &'static str,
    rotation_ccw: usize,
    localization_rescue_used: bool,
    alternate_crop_selected: bool,
    text_refinement_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    paragraph_spacing: Option<text_geometry::ParagraphSpacing>,
    #[serde(skip_serializing_if = "Option::is_none")]
    flat_sheet: Option<boundary_geometry::plane::Plane>,
    #[serde(skip_serializing_if = "Option::is_none")]
    print_directions: Option<text_geometry::PrintComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    print_baselines: Option<text_geometry::BaselineCorrection>,
    structure_refinement_used: bool,
    boundary_refinement_used: bool,
    crease_refinement_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    source_folds_xy: Option<[[[f64; 2]; 2]; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    supplied_folds: Option<FoldReceipt>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detected_fold_review: Option<crease_geometry::polylines::DetectedFoldReview>,
    minimum_cell_jacobian: f64,
    valid_pixels: usize,
    lighting_support_pixels: usize,
    cleaned_edge_pixels: usize,
    paper_seed_pixels: usize,
    illumination_units: &'static str,
}

#[derive(Serialize)]
struct FoldReceipt {
    source_polylines_xy: Vec<Vec<Xy>>,
    grid_rows: Vec<usize>,
    grid_columns: Vec<usize>,
    preserves_fold_angles: bool,
    text_aligned_near_folds: bool,
}

struct Raw {
    image: Vec<Rgb>,
    valid: Vec<bool>,
    paper: Vec<bool>,
}

pub fn cli() -> Result<()> {
    run(Args::parse(), Output::Document)
}

// One worker owns one in-memory filesystem and exactly one scan.
#[cfg(target_os = "emscripten")]
pub fn scan(long_edge: u32) -> i32 {
    let args = Args::try_parse_from([
        "oneshotscan",
        "/photo",
        "-o",
        "/scan.pdf",
        "--overwrite",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--long-edge",
        &long_edge.to_string(),
    ]);
    match args
        .map_err(anyhow::Error::from)
        .and_then(|args| run(args, Output::Document))
    {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("{error:#}");
            1
        }
    }
}

struct RefinedGeometry {
    grid: Grid,
    stage_maps: Vec<(&'static str, Grid)>,
    width: usize,
    height: usize,
    text_refinement_used: bool,
    structure_refinement_used: bool,
    boundary_refinement_used: bool,
    crease_refinement_used: bool,
    visible_edges: boundary_geometry::VisibleEdges,
    source_folds_xy: Option<[[Xy; 2]; 2]>,
    paragraph_spacing: Option<text_geometry::ParagraphSpacing>,
}

fn refine_geometry(
    grid: Grid,
    source: &Mat,
    long_edge: usize,
    geometry_stages: bool,
) -> Result<RefinedGeometry> {
    let (width, height) = grid.output_size(long_edge)?;
    ensure!(
        width.min(height) >= 5,
        "increase --long-edge so both output sides are at least 5 pixels"
    );
    let mut stage_maps = Vec::new();
    let mut record = |name, grid: &Grid| {
        if geometry_stages {
            stage_maps.push((name, grid.clone()));
        }
    };

    record("localized", &grid);
    let (grid, mut text_refinement_used, structure_refinement_used) =
        match text_geometry::refine(&grid, source, width, height)? {
            Some(text_geometry::Refinement::Text(refined)) => (refined, true, false),
            Some(text_geometry::Refinement::Structure { grid, text_used }) => {
                (grid, text_used, true)
            }
            None => (grid, false, false),
        };
    record("text", &grid);
    let boundary = boundary_geometry::refine(&grid, source)?;
    let mut boundary_refinement_used = boundary.is_some();
    let (grid, visible_edges) = boundary.map_or(
        (grid, boundary_geometry::VisibleEdges::default()),
        |boundary| (boundary.grid, boundary.visible),
    );
    record("boundary", &grid);
    let panels = crease_geometry::unfold_panels(&grid, source, [width, height])?;
    let source_folds_xy = panels.as_ref().map(|panels| panels.source_folds);
    let panels_unfolded = panels.is_some();
    let crease = if panels_unfolded {
        panels.map(|panels| panels.grid)
    } else {
        crease_geometry::refine(&grid, source, width, height)?
    };
    let crease_refinement_used = crease.is_some();
    let mut refined_form = false;
    let mut grid = match crease {
        Some(grid) => grid,
        None if structure_refinement_used => {
            if let Some(grid) = rule_geometry::residual::refine(&grid, source, width, height)? {
                refined_form = true;
                let margin = boundary_geometry::recover_margins(&grid, source)?;
                boundary_refinement_used |= margin.is_some();
                let mut grid = margin.unwrap_or(grid);
                text_refinement_used |=
                    text_geometry::refine_outer_text(&mut grid, source, width, height)?;
                rule_geometry::residual::refine_header(grid, source, width, height)?
            } else {
                grid
            }
        }
        None => grid,
    };
    record("surface", &grid);
    if !refined_form
        && let Some(refined) = text_geometry::refine_paragraphs(&grid, source, width, height)?
        && (!panels_unfolded
            || text_geometry::PrintEvidence::read(&grid, source, [width, height])?
                .compare(&refined)
                .and_then(|comparison| comparison.improvement())
                .is_some())
    {
        grid = refined;
        text_refinement_used = true;
    }
    record("row-alignment", &grid);
    let paragraph_spacing =
        if let Some((updated, review)) = text_geometry::refine_paragraph_spacing(&grid, source)? {
            grid = updated;
            text_refinement_used = true;
            Some(review)
        } else {
            None
        };
    record("paragraph", &grid);
    Ok(RefinedGeometry {
        grid,
        stage_maps,
        width,
        height,
        text_refinement_used,
        structure_refinement_used,
        boundary_refinement_used,
        crease_refinement_used,
        visible_edges,
        source_folds_xy,
        paragraph_spacing,
    })
}

#[cfg(feature = "camera")]
pub mod camera;

enum Output {
    Document,
    #[cfg(feature = "camera")]
    CameraPage,
}

fn run(mut args: Args, destination: Output) -> Result<()> {
    let use_default_foreground = !matches!(destination, Output::Document)
        || args.models.is_none()
            && cfg!(any(
                feature = "embedded-models",
                feature = "cuda-worker",
                target_os = "emscripten"
            ));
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
    if let Some(model) = &args.foreground_mask {
        ensure!(
            model.is_file(),
            "foreground model does not exist: {}",
            model.display()
        );
        check_output(model, &output, args.overwrite)?;
    }
    let fold_lines = args
        .fold_lines
        .as_deref()
        .or(args.detected_fold_lines.as_deref())
        .map(|path| {
            check_output(path, &output, args.overwrite)?;
            crease_geometry::polylines::read(path)
        })
        .transpose()?;
    if let Some(directory) = &args.artifacts {
        ensure!(
            directory != &output,
            "scan output and diagnostic directory must differ"
        );
        check_output(&args.image, directory, false)?;
    }

    let mut progress = ScanProgress::new(worker || cfg!(target_os = "emscripten"));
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
    let rotated = (turns != 0)
        .then(|| raster::rotate(&photo, turns))
        .transpose()?;
    let oriented = rotated.as_ref().unwrap_or(&photo);
    let threads = usize::from(args.threads);
    let infer = |gpu, progress: &mut ScanProgress| -> Result<_> {
        progress.update(ScanStep::Load);
        progress.update(ScanStep::Mask);
        let (mask, mut models) =
            models::GridModel::prepare(args.models.as_deref(), threads, gpu, oriented)?;
        progress.update(ScanStep::Grid);
        let oriented_float = float_rgb(oriented)?;
        let prediction = geometry::localized(&mut models, &oriented_float, &mask)?;
        Ok((mask, prediction, models, oriented_float))
    };

    let mut gpu = match device::initialize(args.device, args.gpu_library.as_deref()) {
        Err(error) if worker => device::worker_failure(error),
        result => result?,
    };
    let (mask, prediction, mut models, oriented_float) = match infer(gpu, &mut progress) {
        Err(error) if worker => device::worker_failure(error),
        Err(error) if gpu && matches!(args.device, Device::Auto) => {
            progress.end_line();
            eprintln!("GPU scan failed; retrying on CPU ({error:#})");
            gpu = false;
            infer(false, &mut progress)?
        }
        result => result?,
    };

    progress.update(ScanStep::Refine);
    let original_float = (turns != 0).then(|| float_rgb(&photo)).transpose()?;
    let source = original_float.as_ref().unwrap_or(&oriented_float);
    let long_edge = args.long_edge as usize;
    let (initial, mut source_mask) =
        geometry::source_coordinates(prediction.grid, &photo, &mask, turns)?;
    initial.validate()?;
    let mut localization_rescue_used = prediction.rescue_used;
    let review_crop =
        fold_lines.is_none() && (args.foreground_mask.is_some() || use_default_foreground);
    let refine = |grid| refine_geometry(grid, source, long_edge, args.geometry_stages);
    let propose = || -> Result<_> {
        let proposal = models::predict_mask(
            "foreground-mask.onnx",
            args.foreground_mask.as_deref(),
            threads,
            gpu,
            oriented,
        )?;
        let source_proposal = raster::rotate(&proposal, (4 - turns) % 4)?;
        Ok((proposal, source_proposal))
    };

    // Run the CPU refinement while Vulkan is free to evaluate a likely
    // second crop. The initial outline only guides scheduling. Always
    // apply both acceptance tests to the fully refined outline below.
    let mut prepared = None;
    let mut early_prediction = None;
    let mut standard = if review_crop
        && models.uses_vulkan()
        && boundary_geometry::registration::crop_evidence(&initial, source)
            .is_ok_and(|e| e.eligible())
    {
        std::thread::scope(|scope| {
            let hint = initial.clone();
            let task = scope.spawn(move || refine(initial));
            prepared = Some(propose());
            if let Some(Ok((proposal, rotated))) = &prepared
                && !task.is_finished()
                && boundary_geometry::registration::screen_inner_mask(&hint, rotated)
                    .unwrap_or(false)
            {
                early_prediction = geometry::localized(&mut models, &oriented_float, proposal).ok();
            }
            task.join().expect("geometry worker panicked")
        })?
    } else {
        refine(initial)?
    };
    let mut alternate_crop_selected = false;
    if review_crop {
        let edge = boundary_geometry::registration::crop_evidence(&standard.grid, source)?;
        if edge.eligible() {
            let alternative = || -> Result<_> {
                let (proposal, source_proposal) = prepared.unwrap_or_else(propose)?;
                if !boundary_geometry::registration::screen_inner_mask(
                    &standard.grid,
                    &source_proposal,
                )? {
                    return Ok(None);
                }
                let prediction = match early_prediction {
                    Some(prediction) => prediction,
                    None => geometry::localized(&mut models, &oriented_float, &proposal)?,
                };
                let (grid, mask) =
                    geometry::source_coordinates(prediction.grid, &photo, &proposal, turns)?;
                grid.validate()?;
                Ok(Some((refine(grid)?, mask, prediction.rescue_used)))
            };
            if let Ok(Some((variant, mask, used_rescue))) = alternative()
                && (standard.source_folds_xy.is_none() || variant.source_folds_xy.is_some())
                && boundary_geometry::registration::review_inner_crop(
                    &standard.grid,
                    &variant.grid,
                    source,
                    edge,
                )?
            {
                standard = variant;
                source_mask = mask;
                localization_rescue_used = used_rescue;
                alternate_crop_selected = true;
            }
        }
    }
    drop(models);
    drop(rotated);
    let source = original_float.unwrap_or(oriented_float);
    let RefinedGeometry {
        mut grid,
        mut stage_maps,
        width,
        height,
        mut text_refinement_used,
        structure_refinement_used,
        mut boundary_refinement_used,
        crease_refinement_used,
        visible_edges,
        source_folds_xy,
        paragraph_spacing,
    } = standard;
    // A verified planar projection already fixes all interior coordinates.
    // Preserve explicit fold evidence and avoid fitting print noise on flat sheets.
    let flat_sheet = if source_folds_xy.is_none()
        && fold_lines.is_none()
        && let Some((updated, review)) = boundary_geometry::plane::refine(&grid, &source)?
    {
        grid = updated;
        boundary_refinement_used = true;
        Some(review)
    } else {
        None
    };
    if args.geometry_stages {
        stage_maps.push(("plane", grid.clone()));
    }
    let print_directions = if flat_sheet.is_none()
        && let Some((updated, review)) = text_geometry::refine_directions(&grid, &source)?
    {
        grid = updated;
        text_refinement_used = true;
        Some(review)
    } else {
        None
    };
    if args.geometry_stages {
        stage_maps.push(("directions", grid.clone()));
    }
    let print_baselines = if flat_sheet.is_none()
        && let Some((updated, review)) =
            text_geometry::refine_baselines(&grid, &source, [width, height])?
    {
        grid = updated;
        text_refinement_used = true;
        Some(review)
    } else {
        None
    };
    if args.geometry_stages {
        stage_maps.push(("baselines", grid.clone()));
    }
    let before_supplied_folds =
        (args.artifacts.is_some() && fold_lines.is_some()).then(|| grid.clone());
    let mut detected_fold_review = None;
    let unfolded = match fold_lines {
        Some(lines) if args.detected_fold_lines.is_some() => {
            let (unfolded, review) = crease_geometry::polylines::review_detected(
                &grid,
                lines,
                &source,
                [width, height],
            )?;
            detected_fold_review = Some(review);
            unfolded
        }
        Some(lines) => {
            let mut folds = crease_geometry::polylines::unfold(&grid, lines)?;
            let aligned = folds.refine_print(&source, width, height)?;
            Some((folds, aligned))
        }
        None => None,
    };
    let supplied_folds = unfolded.map(|(folds, text_aligned_near_folds)| {
        text_refinement_used |= text_aligned_near_folds;
        grid = folds.grid;
        FoldReceipt {
            source_polylines_xy: folds.source_lines,
            grid_rows: folds.rows,
            grid_columns: folds.columns,
            preserves_fold_angles: folds.preserves_fold_angles,
            text_aligned_near_folds,
        }
    });
    boundary_refinement_used |= detected_fold_review
        .as_ref()
        .is_some_and(|review| review.contour.is_some());
    let crease_refinement_used = crease_refinement_used
        || (supplied_folds.is_some()
            && detected_fold_review.as_ref().is_none_or(|review| {
                matches!(review.method, Some("mesh refit" | "projective fold faces"))
            }));
    let jacobian = grid.validate()?;

    let projected_hw = [height, width];
    let source_size = [source.cols() as usize, source.rows() as usize];
    let (width, height) =
        geometry::aspect::render_size(&grid, source_size, (width, height), flat_sheet.is_some())
            .unwrap_or((width, height));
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

    #[cfg(target_os = "emscripten")]
    raster::write_rgb(Path::new("/scan.png"), height, width, &correction.image)?;

    #[cfg(feature = "camera")]
    if matches!(destination, Output::CameraPage) {
        return pdf::publish(&output, false, |file| {
            let quality = core::Vector::from_iter([opencv::imgcodecs::IMWRITE_JPEG_QUALITY, 94]);
            file.write_all(&raster::encode_rgb(
                ".jpg",
                height,
                width,
                &correction.image,
                &quality,
            )?)?;
            Ok(())
        });
    }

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
            ocr: args.ocr.as_deref(),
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
        projected_hw,
        grid_hw: [grid.height, grid.width],
        grid_alignment: "endpoints",
        rotation_ccw: 90 * turns,
        localization_rescue_used,
        alternate_crop_selected,
        text_refinement_used,
        paragraph_spacing,
        flat_sheet,
        print_directions,
        print_baselines,
        structure_refinement_used,
        boundary_refinement_used,
        crease_refinement_used,
        source_folds_xy,
        supplied_folds,
        detected_fold_review,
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
    write_grid(&path("backward-map.npy"), &grid)?;
    for (stage, grid) in stage_maps {
        write_grid(&path(&format!("stage-{stage}.npy")), &grid)?;
    }
    if let Some(grid) = before_supplied_folds {
        write_grid(&path("before-supplied-folds.npy"), &grid)?;
    }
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
        image: vec![[0.; 3]; width * height],
        valid: vec![false; width * height],
        paper: vec![false; width * height],
    };

    let band = raster::band_size(width, height);
    let bands = raw
        .image
        .chunks_mut(band)
        .zip(raw.valid.chunks_mut(band))
        .zip(raw.paper.chunks_mut(band));
    raster::parallel_bands(bands, |index, ((image, valid), support)| {
        for (row, pixels) in image.chunks_exact_mut(width).enumerate() {
            let y = index * band / width + row;
            let v = unit_position(y, height);
            for (x, pixel) in pixels.iter_mut().enumerate() {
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

                let i = row * width + x;
                *pixel = rgb;
                valid[i] = inside;
                support[i] = paper || inside && visible_edges.contains(u, v);
            }
        }
    });
    visible_edges.extend_paper(&raw.image, &raw.valid, &mut raw.paper, [width, height]);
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

fn write_grid(path: &Path, grid: &Grid) -> Result<()> {
    write_npy(
        path,
        "<f8",
        (grid.height, grid.width, 2),
        grid.points.iter().flatten().map(|v| v.to_le_bytes()),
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
