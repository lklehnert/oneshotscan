"""Command-line entry points for photo scanning and dataset preparation."""

import argparse
import json
from pathlib import Path

from oneshotscan.data.io import read_rgb
from oneshotscan.geometry.grid import GridSpec


def _scan(arguments):
    import os
    import torch

    output = Path(arguments.output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Scan output requires a fresh directory")

    if arguments.backend != "raw" and arguments.render_device != "cpu":
        raise ValueError("--render-device cuda is only supported by the raw backend")

    device = arguments.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if arguments.backend == "raw":
        from oneshotscan.pipeline.raw_scan import RawScanner, save_raw_scan

        if arguments.threads < 1:
            raise ValueError("Threads must be positive")
        torch.set_num_threads(arguments.threads)
        if not Path(arguments.checkpoint).is_file():
            raise FileNotFoundError(
                "Missing UVDoc weights. Run: python scripts/download_raw_model.py "
                "(or supply --checkpoint PATH). See docs/raw-scanner.md."
            )
        mask_checkpoint = Path(arguments.mask_checkpoint)
        if arguments.quality == "framed" and not mask_checkpoint.is_file():
            raise FileNotFoundError(
                "Missing foreground weights. Run: python scripts/download_docres_models.py --only mask "
                "(713 MB; inference never downloads). Or use --quality balanced."
            )
        scanner = RawScanner(
            arguments.checkpoint,
            device=device,
            quality=arguments.quality,
            mask_checkpoint=mask_checkpoint if arguments.quality == "framed" else None,
            refine_boundary=arguments.refine_boundary,
        )
        result = scanner.scan(
            read_rgb(arguments.image),
            long_edge=arguments.long_edge,
            aspect_ratio=arguments.aspect_ratio,
            rotate=arguments.rotate,
            crop=arguments.crop,
            render_device=arguments.render_device,
        )
        save_raw_scan(output, result)
        return result["diagnostics"]

    from oneshotscan.pipeline.scanner import PhotoScanner, ScanModelAssets, save_scan

    directory = os.environ.get("ONESHOTSCAN_MODELS")
    assets = (
        ScanModelAssets.from_directory(directory) if directory else ScanModelAssets()
    )
    scanner = PhotoScanner(assets, device=device)
    result = scanner.scan(read_rgb(arguments.image))
    save_scan(output, result)
    return result["diagnostics"]


def _normalize_illumination(arguments):
    from oneshotscan.lighting.illumination import (
        IlluminationConfig,
        normalize_scan_file,
    )

    return normalize_scan_file(
        arguments.image,
        arguments.output,
        valid_path=arguments.valid,
        config=IlluminationConfig(max_gain=arguments.max_gain),
        checkpoint_path=arguments.checkpoint,
    )


def _uvdoc_protocol(arguments):
    from oneshotscan.data.uvdoc import create_protocol

    protocol = create_protocol(arguments.index, arguments.output)
    return {"protocol": arguments.output, "counts": protocol["counts"]}


def _uvdoc_download(arguments):
    from oneshotscan.data.uvdoc import download_captures

    return download_captures(
        arguments.protocol,
        arguments.output,
        splits=tuple(arguments.splits),
        budget_bytes=round(arguments.budget_mib * 1024**2),
        existing_roots=tuple(Path(root) for root in arguments.reuse),
        allow_test=arguments.allow_test,
    )


def _uvdoc_import(arguments):
    from oneshotscan.data.uvdoc import import_captures

    return import_captures(
        arguments.protocol,
        arguments.raw,
        arguments.output,
        spec=GridSpec(arguments.rows, arguments.cols),
        image_size=arguments.image_size,
        splits=tuple(arguments.splits),
        allow_test=arguments.allow_test,
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Ordinary-photo document geometry and illumination correction"
    )
    commands = root.add_subparsers(dest="command", required=True)

    scan = commands.add_parser("scan", help="Scan one unmarked RGB photograph")
    scan.add_argument("--image", required=True)
    scan.add_argument("--output", required=True, help="New output directory")
    scan.add_argument("--backend", choices=["raw", "research"], default="raw")
    scan.add_argument("--checkpoint", default="artifacts/models/uvdoc.pkl")
    scan.add_argument(
        "--quality",
        choices=["fast", "balanced", "framed"],
        default="balanced",
        help="fast: v1 single view; balanced: four-view consensus; framed: learned page framing (extra mask weights; can regress)",
    )
    scan.add_argument("--mask-checkpoint", default="artifacts/models/mbd.pkl")
    scan.add_argument(
        "--refine-boundary",
        action="store_true",
        help="Experimental conservative RGB-edge coordinate refinement; can regress",
    )
    scan.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    scan.add_argument(
        "--render-device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Raw RGB renderer (independent of the geometry inference device)",
    )
    scan.add_argument("--long-edge", type=int, default=2400)
    scan.add_argument(
        "--crop",
        choices=["auto", "none"],
        default="none",
        help="Full frame by default; auto is experimental contrast-based framing",
    )
    scan.add_argument("--threads", type=int, default=2)
    scan.add_argument("--aspect-ratio", type=float, help="Output width / height")
    scan.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="Rotate analysis frame CCW; output follows this orientation",
    )
    scan.set_defaults(handler=_scan)

    lighting = commands.add_parser(
        "normalize-illumination", help="Correct illumination in a rectified image"
    )
    lighting.add_argument("--image", required=True)
    lighting.add_argument("--output", required=True)
    lighting.add_argument("--valid")
    lighting.add_argument("--checkpoint")
    lighting.add_argument("--max-gain", type=float, default=8.0)
    lighting.set_defaults(handler=_normalize_illumination)

    protocol = commands.add_parser(
        "uvdoc-protocol", help="Define geometry-disjoint UVDoc development splits"
    )
    protocol.add_argument("--index", required=True)
    protocol.add_argument("--output", required=True)
    protocol.set_defaults(handler=_uvdoc_protocol)

    download = commands.add_parser(
        "uvdoc-download", help="Download a bounded UVDoc capture selection"
    )
    download.add_argument("--protocol", required=True)
    download.add_argument("--output", required=True)
    download.add_argument("--splits", nargs="+", default=["train", "validation"])
    download.add_argument("--budget-mib", type=float, default=2048)
    download.add_argument("--reuse", nargs="*", default=[])
    download.add_argument("--allow-test", action="store_true")
    download.set_defaults(handler=_uvdoc_download)

    importer = commands.add_parser(
        "uvdoc-import", help="Import UVDoc reference geometry for development"
    )
    importer.add_argument("--protocol", required=True)
    importer.add_argument("--raw", required=True)
    importer.add_argument("--output", required=True)
    importer.add_argument("--rows", type=int, default=9)
    importer.add_argument("--cols", type=int, default=7)
    importer.add_argument("--image-size", type=int, default=512)
    importer.add_argument("--splits", nargs="+", default=["train", "validation"])
    importer.add_argument("--allow-test", action="store_true")
    importer.set_defaults(handler=_uvdoc_import)
    return root


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)

    try:
        report = arguments.handler(arguments)
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ImportError,
    ) as error:
        parser().error(str(error))

    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0
