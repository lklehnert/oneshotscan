"""Diagnose lighting limits using the frozen UVDoc development split only."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json, write_rgb
from oneshotscan.lighting.illumination import (
    linear_to_srgb,
    normalize_illumination,
    srgb_to_linear,
)
from oneshotscan.lighting.illumination_inference import normalize_with_unet
from oneshotscan.lighting.illumination_model import (
    load_lighting_checkpoint,
    predict_lighting_field,
)
from oneshotscan.lighting.illumination_shadow_data import (
    DOMAINS,
    ShadowPairs,
    shadow_metrics,
    summarize_shadow_records,
)


def apply_field(image, light, cap, valid, *, encoded=False):
    if encoded:
        gain = np.minimum(0.97 / np.maximum(linear_to_srgb(light), 1e-6), cap)
        result = np.clip(image * gain, 0, 1)
    else:
        white = float(srgb_to_linear(np.array([[0.97]], dtype=np.float32))[0, 0])
        gain = np.minimum(white / np.maximum(light, 1e-6), cap)
        result = linear_to_srgb(srgb_to_linear(image) * gain)

    result[~valid] = image[~valid]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    output = Path(arguments.output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Development diagnostics need a fresh output directory")

    if not torch.cuda.is_available():
        raise RuntimeError("The requested diagnostic uses CUDA; no CPU fallback")

    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.6)
    data = ShadowPairs(arguments.manifest, "validation")
    model, metadata = load_lighting_checkpoint(arguments.checkpoint)

    if metadata["training_sources"] != ["uvdoc-raw"]:
        raise ValueError("Diagnostic initialization must retain UVDoc-only provenance")

    model.cuda().eval()
    output.mkdir(parents=True)
    records = []
    selected = set(np.linspace(0, len(data) - 1, 6, dtype=int).tolist())

    for index in range(len(data)):
        for domain in DOMAINS:
            image, target, valid, blank, _ = data.pair(index, domain=domain)
            current = normalize_with_unet(image, valid, model)
            classical = normalize_illumination(image, valid)
            variants = {
                "raw": image,
                "classical_linear_cap8": classical.image,
                "v1_linear_cap8": current.image,
            }
            field = current.illumination

            for cap in (32, 64):
                value = apply_field(image, field, cap, valid)
                value[current.confidence == 0] = image[current.confidence == 0]
                variants[f"v1_same_field_linear_cap{cap}"] = value

            encoded = apply_field(image, field, 8, valid, encoded=True)
            encoded[current.confidence == 0] = image[current.confidence == 0]
            variants["v1_same_field_encoded_cap8"] = encoded
            prior_encoded = apply_field(
                image, classical.illumination, 8, valid, encoded=True
            )
            prior_encoded[classical.confidence == 0] = image[classical.confidence == 0]
            variants["classical_encoded_cap8"] = prior_encoded
            tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))[
                None
            ].cuda()
            present = torch.from_numpy(valid)[None].cuda()

            with torch.no_grad():
                native_field = (
                    predict_lighting_field(model, tensor, present)[0]
                    .cpu()
                    .numpy()
                    .transpose(1, 2, 0)
                )

            variants["v1_native_field_linear_cap8"] = apply_field(
                image, native_field, 8, valid
            )
            variants["v1_native_field_encoded_cap8"] = apply_field(
                image, native_field, 8, valid, encoded=True
            )

            # Oracle comparisons establish limits during development evaluation.
            # No oracle value is supplied to any reference-free variant above.
            linear = srgb_to_linear(image)
            expected = srgb_to_linear(target)
            ideal_gain = expected / np.maximum(linear, 1e-7)
            white = float(srgb_to_linear(np.array([[0.97]], dtype=np.float32))[0, 0])
            ideal_field = white / np.maximum(ideal_gain, 1e-5)

            for cap in (8, 32, 64):
                variants[f"oracle_linear_cap{cap}"] = apply_field(
                    image, ideal_field, cap, valid
                )

            small = cv2.resize(ideal_field, (224, 320), interpolation=cv2.INTER_AREA)
            expanded = cv2.resize(
                small, image.shape[1::-1], interpolation=cv2.INTER_LINEAR
            )
            variants["oracle_field_320_linear_cap64"] = apply_field(
                image, expanded, 64, valid
            )
            record = {
                "id": data.entries[index]["id"],
                "domain": domain,
                "methods": {
                    name: shadow_metrics(value, target, valid, blank)
                    for name, value in variants.items()
                },
            }
            records.append(record)

            if index in selected:
                directory = output / "examples" / record["id"] / domain
                write_rgb(directory / "raw.png", image)
                write_rgb(directory / "target.png", target)

                for name, value in variants.items():
                    if not name.startswith("oracle"):
                        write_rgb(directory / f"{name}.png", value)

        if (index + 1) % 20 == 0:
            print(json.dumps({"development_geometries": index + 1}), flush=True)

    report = {
        "schema": "flatscan-development-shadow-diagnosis-v1",
        "scope": "126 development geometries in two fixed formation domains; no benchmark access",
        "oracle_scope": "development scoring bounds only; never model inputs",
        "manifest_sha256": hashlib.sha256(
            Path(arguments.manifest).read_bytes()
        ).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(
            Path(arguments.checkpoint).read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summarize_shadow_records(records),
        "per_sample": records,
    }
    write_json(output / "report.json", report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
