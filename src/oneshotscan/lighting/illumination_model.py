"""Small supervised illumination U-Net predicting a lighting field."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.lighting.illumination import normalize_illumination, srgb_to_linear


SCHEMA = "flatscan-illumination-unet-v1"
DATA_SCHEMA = "flatscan-uvdoc-illumination-data-v1"


@dataclass(frozen=True)
class LightingModelConfig:
    channels: int = 16
    minimum_light: float = 0.02
    max_gain: float = 8.0
    paper_white: float = 0.97
    architecture: str = "direct"

    def __post_init__(self):
        if self.architecture not in {"direct", "residual-envelope"}:
            raise ValueError(
                "Lighting architecture must be direct or residual-envelope"
            )

        if (
            not isinstance(self.channels, int)
            or isinstance(self.channels, bool)
            or not 4 <= self.channels <= 32
        ):
            raise ValueError("Lighting U-Net width must be an integer between 4 and 32")

        if not 0 < self.minimum_light < 1 or not 1 <= self.max_gain <= 32:
            raise ValueError("Lighting range and gain must be positive and bounded")

        if not 0.5 <= self.paper_white <= 0.99:
            raise ValueError("Lighting target white must lie between 0.5 and 0.99")


class LightingBlock(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.ReLU(),
        )


class IlluminationUNet(nn.Module):
    """Three skip levels predict bounded linear-light RGB paper illumination."""

    def __init__(self, config=LightingModelConfig()):
        super().__init__()
        self.config = config
        width = config.channels
        widths = (width, 2 * width, 4 * width, 6 * width)
        self.encoder = nn.ModuleList(
            [
                LightingBlock(
                    (
                        (7 if config.architecture == "residual-envelope" else 3)
                        if i == 0
                        else widths[i - 1]
                    ),
                    channels,
                )
                for i, channels in enumerate(widths)
            ]
        )
        self.up = nn.ModuleList(
            [
                nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)
                for i in (3, 2, 1)
            ]
        )
        self.decoder = nn.ModuleList(
            [LightingBlock(2 * widths[i - 1], widths[i - 1]) for i in (3, 2, 1)]
        )
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(
            self.head.bias, 0.0 if config.architecture == "residual-envelope" else 2.0
        )

    def forward(self, image, prior=None, support=None):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or any(size % 8 for size in image.shape[2:])
        ):
            raise ValueError(
                "Lighting input must be NCHW RGB with spatial multiples of eight"
            )

        if self.config.architecture == "residual-envelope":
            if (
                prior is None
                or support is None
                or prior.shape != image.shape
                or support.shape != image.shape[:1] + (1,) + image.shape[2:]
            ):
                raise ValueError(
                    "Residual lighting needs matching prior RGB and B1HW support"
                )

            feature = torch.cat((image, prior, support), dim=1)
        else:
            feature = image

        skips = []

        for number, block in enumerate(self.encoder):
            if number:
                feature = F.avg_pool2d(feature, 2)

            feature = block(feature)
            skips.append(feature)

        for up, block, skip in zip(
            self.up, self.decoder, reversed(skips[:-1]), strict=True
        ):
            feature = block(torch.cat((up(feature), skip), dim=1))

        if self.config.architecture == "residual-envelope":
            residual = np.log(2.0) * torch.tanh(self.head(feature)) * support
            return (prior * torch.exp(residual)).clamp(self.config.minimum_light, 1.0)

        log_light = np.log(self.config.minimum_light) * (
            1 - torch.sigmoid(self.head(feature))
        )
        return torch.exp(log_light)


def envelope_prior(image, valid, config):
    """Derive inference inputs from observed pixels, never reference illumination."""
    from oneshotscan.lighting.illumination import IlluminationConfig

    fields, supports = [], []
    white = ((config.paper_white + 0.055) / 1.055) ** 2.4
    pixels = image.detach().cpu().numpy().transpose(0, 2, 3, 1)

    for observed, present in zip(pixels, valid.cpu().numpy(), strict=True):
        result = normalize_illumination(
            observed,
            present,
            IlluminationConfig(
                paper_white=config.paper_white, max_gain=config.max_gain
            ),
        )
        fields.append(white / result.gain)
        supports.append(result.confidence)

    prior = torch.from_numpy(np.stack(fields).transpose(0, 3, 1, 2)).to(image.device)
    support = torch.from_numpy(np.stack(supports)[:, None]).to(image.device)
    return prior, support


def predict_lighting_field(model, image, valid):
    if model.config.architecture == "residual-envelope":
        prior, support = envelope_prior(image, valid, model.config)
        return model(image, prior, support)

    return model(image)


def to_linear(image):
    return torch.where(
        image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4)
    )


def to_srgb(image):
    image = image.clamp(0, 1)
    # Clamp the unused power branch to keep black-pixel gradients finite.
    return torch.where(
        image <= 0.0031308,
        image * 12.92,
        1.055 * image.clamp_min(1e-8).pow(1 / 2.4) - 0.055,
    )


def corrected_pixels(image, light, config):
    white = ((config.paper_white + 0.055) / 1.055) ** 2.4
    gain = (white / light.clamp_min(1e-6)).clamp(max=config.max_gain)
    return to_srgb(to_linear(image) * gain), gain


def lighting_loss(predicted, truth, image, albedo, valid, config):
    if (
        predicted.shape != truth.shape
        or predicted.shape != image.shape
        or valid.shape != image.shape[:1] + image.shape[2:]
    ):
        raise ValueError(
            "Lighting loss needs matching RGB fields and a BHW validity mask"
        )

    weight = valid[:, None].to(predicted.dtype)
    denominator = (3 * weight.sum()).clamp_min(1)
    difference = torch.log(predicted.clamp_min(1e-6)) - torch.log(truth.clamp_min(1e-6))
    field_loss = (difference.abs() * weight).sum() / denominator
    edge_sum = predicted.sum() * 0
    edge_count = predicted.new_zeros(())

    for axis in (2, 3):
        first = [slice(None)] * 4
        second = [slice(None)] * 4
        first[axis] = slice(None, -1)
        second[axis] = slice(1, None)
        edge = difference[tuple(second)] - difference[tuple(first)]
        present = weight[tuple(second)] * weight[tuple(first)]
        edge_sum = edge_sum + (edge.abs() * present).sum()
        edge_count = edge_count + 3 * present.sum()

    edge_loss = edge_sum / edge_count.clamp_min(1)
    corrected, _ = corrected_pixels(image, predicted, config)
    white = ((config.paper_white + 0.055) / 1.055) ** 2.4
    target = to_srgb(albedo * white)
    texture_loss = ((corrected - target).abs() * weight).sum() / denominator
    total = field_loss + 0.25 * edge_loss + 0.5 * texture_loss
    return total, {
        "total": float(total.detach()),
        "log_illumination": float(field_loss.detach()),
        "illumination_edge": float(edge_loss.detach()),
        "texture_mae": float(texture_loss.detach()),
    }


def load_lighting_manifest(path):
    path = Path(path)
    manifest = json.loads(path.read_text())

    if (
        manifest.get("schema") != DATA_SCHEMA
        or manifest.get("source_dataset") != "uvdoc-raw"
    ):
        raise ValueError("Illumination training is restricted to prepared UVDoc data")

    protocol = path.parent / "protocol.json"

    if hashlib.sha256(protocol.read_bytes()).hexdigest() != manifest.get(
        "protocol_sha256"
    ):
        raise ValueError("Illumination protocol changed after data preparation")

    geometry_splits = {}
    family_splits = {}
    root = path.parent.resolve()

    for item in manifest["samples"]:
        if item.get("source_dataset") != "uvdoc-raw" or item["split"] not in {
            "train",
            "validation",
        }:
            raise ValueError("Only UVDoc development geometries may influence fitting")

        previous = geometry_splits.setdefault(item["geometry_id"], item["split"])

        if previous != item["split"]:
            raise ValueError("Lighting geometry leakage across splits")

        for field, hash_field in (
            ("shading_path", "shading_sha256"),
            ("valid_path", "valid_sha256"),
        ):
            candidate = (root / item[field]).resolve()

            if (
                not candidate.is_relative_to(root)
                or hashlib.sha256(candidate.read_bytes()).hexdigest()
                != item[hash_field]
            ):
                raise ValueError(
                    "Lighting sample path or hash differs from its manifest"
                )

    for item in manifest["textures"]:
        if (
            item["split"] not in {"train", "validation"}
            or not item["family"].isdigit()
            or not 6 <= int(item["family"]) <= 59
        ):
            raise ValueError("Unsupported illumination texture source")

        previous = family_splits.setdefault(item["family"], item["split"])
        candidate = (root / item["path"]).resolve()

        if previous != item["split"]:
            raise ValueError("Lighting texture-family leakage across splits")

        if (
            not candidate.is_relative_to(root)
            or hashlib.sha256(candidate.read_bytes()).hexdigest() != item["sha256"]
        ):
            raise ValueError("Lighting texture path or hash differs from its manifest")

    return manifest


class LightingPairs:
    def __init__(self, manifest_path, manifest, split):
        from PIL import Image
        import cv2

        self.root = Path(manifest_path).parent
        self.samples = [item for item in manifest["samples"] if item["split"] == split]
        self.textures = [
            item for item in manifest["textures"] if item["split"] == split
        ]
        self.shading = []
        self.valid = []
        self.albedo = []
        height, width = manifest["output_hw"]

        if not self.samples or not self.textures:
            raise ValueError("Lighting needs nonempty geometry and texture splits")

        for item in self.samples:
            self.shading.append(
                srgb_to_linear(read_rgb(self.root / item["shading_path"]))
            )

            with Image.open(self.root / item["valid_path"]) as mask:
                # write_rgb emits RGB masks. Decode one binary luminance plane.
                values = np.asarray(mask.convert("L"))

            if values.shape != (height, width) or not np.isin(values, (0, 255)).all():
                raise ValueError("Lighting validity needs a binary HW plane")

            self.valid.append(values == 255)

        for item in self.textures:
            texture = read_rgb(self.root / item["path"])
            texture = cv2.resize(texture, (width, height), interpolation=cv2.INTER_AREA)
            # Area interpolation can overshoot white by float32 roundoff.
            texture = np.clip(texture, 0.0, 1.0)
            self.albedo.append(texture)

    def pair(self, geometry_index, texture_index, rng=None):
        light = self.shading[geometry_index].copy()
        texture = self.albedo[texture_index].copy()
        valid = self.valid[geometry_index].copy()
        blend = 0.9

        if rng is not None:
            light *= rng.uniform(0.7, 1.2) * rng.uniform(0.95, 1.05, size=(1, 1, 3))
            light = np.clip(light, 0.02, 1)
            blend = rng.uniform(0.75, 1.0)

            if rng.random() < 0.5:
                texture = texture[:, ::-1]

        albedo = srgb_to_linear(np.clip((1 - blend) + blend * texture, 0.0, 1.0))
        linear = np.clip(albedo * light, 0, 1)
        # Camera response is applied after physical linear-light multiplication.
        image = np.where(
            linear <= 0.0031308,
            12.92 * linear,
            1.055 * np.maximum(linear, 0).astype(np.float32) ** (1 / 2.4) - 0.055,
        )
        image[~valid] = 1
        return image.astype(np.float32), light.astype(np.float32), albedo, valid

    def batch(self, pairs, device, rng=None):
        arrays = [self.pair(first, second, rng) for first, second in pairs]
        result = []

        for index in range(4):
            value = np.stack([item[index] for item in arrays])

            if index < 3:
                value = value.transpose(0, 3, 1, 2)

            result.append(torch.from_numpy(np.ascontiguousarray(value)).to(device))

        return result


@torch.no_grad()
def evaluate_lighting(model, dataset, *, baseline=False):
    device = next(model.parameters()).device
    model.eval()
    sums = {
        "uncorrected_mae": 0.0,
        "corrected_mae": 0.0,
        "ink_mae": 0.0,
        "paper_mae": 0.0,
    }
    counts = {key: 0 for key in sums}
    baseline_sum = 0.0
    baseline_count = 0
    white = ((model.config.paper_white + 0.055) / 1.055) ** 2.4

    for start in range(0, len(dataset.samples), 8):
        pairs = [
            (index, index % len(dataset.textures))
            for index in range(start, min(start + 8, len(dataset.samples)))
        ]
        image, truth, albedo, valid = dataset.batch(pairs, device)
        field = predict_lighting_field(model, image, valid)
        corrected, _ = corrected_pixels(image, field, model.config)
        target = to_srgb(albedo * white)
        masks = {
            "uncorrected_mae": valid,
            "corrected_mae": valid,
            "ink_mae": valid & (albedo.mean(dim=1) < 0.3),
            "paper_mae": valid & (albedo.min(dim=1).values > 0.8),
        }

        for key, mask in masks.items():
            difference = (
                image - target if key == "uncorrected_mae" else corrected - target
            )
            sums[key] += float((difference.abs() * mask[:, None]).sum())
            counts[key] += int(mask.sum()) * 3

        if baseline:
            for pixels, expected, mask in zip(
                image.cpu().numpy(),
                target.cpu().numpy(),
                valid.cpu().numpy(),
                strict=True,
            ):
                output = normalize_illumination(pixels.transpose(1, 2, 0), mask).image
                baseline_sum += float(
                    np.abs(output - expected.transpose(1, 2, 0))[mask].sum()
                )
                baseline_count += int(mask.sum()) * 3

    report = {key: sums[key] / max(1, counts[key]) for key in sums}
    report["validation_geometries"] = len(dataset.samples)

    if baseline:
        report["classical_mae"] = baseline_sum / max(1, baseline_count)

    return report


def save_lighting_checkpoint(path, model, metadata):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "config": asdict(model.config),
            "state_dict": model.state_dict(),
            "metadata": metadata,
        },
        temporary,
    )
    temporary.replace(path)


def load_lighting_checkpoint(path):
    item = torch.load(path, map_location="cpu", weights_only=True)

    if item.get("schema") != SCHEMA:
        raise ValueError("Expected an explicit lighting U-Net checkpoint")

    model = IlluminationUNet(LightingModelConfig(**item["config"]))
    model.load_state_dict(item["state_dict"], strict=True)
    return model.eval(), item["metadata"]


def train_lighting(
    manifest_path,
    output_directory,
    *,
    steps=4000,
    batch_size=8,
    seed=61,
    evaluation_interval=500,
    architecture="direct",
):
    manifest_path, output = Path(manifest_path), Path(output_directory)
    manifest = load_lighting_manifest(manifest_path)

    if min(steps, batch_size, evaluation_interval) < 1:
        raise ValueError("Lighting training limits must be positive")

    if output.exists():
        raise FileExistsError("Lighting training requires a fresh run directory")

    if not torch.cuda.is_available():
        raise RuntimeError("Lighting training requires CUDA; no CPU fallback")

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda")
    train = LightingPairs(manifest_path, manifest, "train")
    validation = LightingPairs(manifest_path, manifest, "validation")
    model = IlluminationUNet(LightingModelConfig(architecture=architecture)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005
    )
    rng = np.random.default_rng(seed)
    metadata = {
        "architecture": architecture,
        "training_sources": ["uvdoc-raw"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_geometries": [item["geometry_id"] for item in train.samples],
        "validation_geometries": [item["geometry_id"] for item in validation.samples],
        "train_textures": [item["name"] for item in train.textures],
        "validation_textures": [item["name"] for item in validation.textures],
        "device_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "output": "linear-light illumination RGB; corrected pixels use bounded gain",
        "composition": (
            "linear-light simulation using only UVDoc textures and captured "
            "blank-paper lighting"
        ),
        "selection": "validation corrected-image MAE; whole geometry and texture families held out",
    }
    output.mkdir()
    write_json(output / "configuration.json", metadata)
    initial = evaluate_lighting(model, validation, baseline=True)
    write_json(output / "initial-validation.json", initial)
    best = float("inf")
    best_step = 0
    best_validation = None
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            pairs = list(
                zip(
                    rng.integers(0, len(train.samples), batch_size),
                    rng.integers(0, len(train.textures), batch_size),
                    strict=True,
                )
            )
            image, truth, albedo, valid = train.batch(pairs, device, rng)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, components = lighting_loss(
                predict_lighting_field(model, image, valid),
                truth,
                image,
                albedo,
                valid,
                model.config,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite illumination training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            schedule.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **components}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % evaluation_interval == 0 or step == steps:
                evaluation = evaluate_lighting(model, validation)
                write_json(output / f"validation-{step}.json", evaluation)
                print(json.dumps({"step": step, "validation": evaluation}), flush=True)

                if evaluation["corrected_mae"] < best:
                    best = evaluation["corrected_mae"]
                    best_step = step
                    best_validation = evaluation
                    save_lighting_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

    save_lighting_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "initial_validation": initial,
        "best_step": best_step,
        "best_validation": best_validation,
        "duration_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    write_json(output / "run.json", report)
    return report


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Train a UVDoc-only illumination U-Net"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument(
        "--architecture", choices=("direct", "residual-envelope"), default="direct"
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            train_lighting(
                arguments.manifest,
                arguments.output,
                steps=arguments.steps,
                architecture=arguments.architecture,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
