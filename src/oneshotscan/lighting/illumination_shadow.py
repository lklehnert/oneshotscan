"""Two-scale, source-pixel shadow correction with UVDoc-only supervision."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination_model import (
    IlluminationUNet,
    LightingModelConfig,
    envelope_prior,
    load_lighting_checkpoint,
    to_linear,
    to_srgb,
)
from oneshotscan.lighting.illumination_shadow_data import (
    DOMAINS,
    ShadowPairs,
    shadow_metrics,
    summarize_shadow_records,
)


SCHEMA = "flatscan-shadow-field-v2"


@dataclass(frozen=True)
class ShadowFieldConfig:
    channels: int = 16
    detail_channels: int = 16
    correction_space: str = "linear"
    max_gain: float = 32.0
    paper_white: float = 0.97
    minimum_field: float = 0.001

    def __post_init__(self):
        if self.correction_space not in DOMAINS:
            raise ValueError("Correction space must be linear or encoded")

        if (
            not isinstance(self.channels, int)
            or not isinstance(self.detail_channels, int)
            or not 4 <= self.channels <= 32
            or not 4 <= self.detail_channels <= 32
            or not np.isfinite(self.max_gain)
            or not 1 <= self.max_gain <= 64
            or not 0.5 <= self.paper_white <= 0.99
            or not 0 < self.minimum_field < 0.05
        ):
            raise ValueError("Shadow-field widths and correction bounds are invalid")


class DetailBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.pointwise = nn.Conv2d(channels, channels, 1)

    def forward(self, feature):
        return F.relu(feature + self.pointwise(F.relu(self.depthwise(feature))))


class ShadowFieldUNet(nn.Module):
    """Global 320x224 context plus a native-detail branch; output is lighting only."""

    def __init__(self, config=ShadowFieldConfig()):
        super().__init__()
        self.config = config
        self.coarse = IlluminationUNet(
            LightingModelConfig(
                channels=config.channels,
                architecture="residual-envelope",
            )
        )
        self.detail_input = nn.Conv2d(13, config.detail_channels, 1)
        self.detail = nn.Sequential(
            *[DetailBlock(config.detail_channels, dilation) for dilation in (1, 2, 4)]
        )
        self.detail_head = nn.Conv2d(config.detail_channels, 3, 1)
        nn.init.zeros_(self.detail_head.weight)
        nn.init.zeros_(self.detail_head.bias)

    def _coarse_logits(self, image, prior, support):
        feature = torch.cat((image, prior, support), dim=1)
        skips = []

        for number, block in enumerate(self.coarse.encoder):
            if number:
                feature = F.avg_pool2d(feature, 2)

            feature = block(feature)
            skips.append(feature)

        for up, block, skip in zip(
            self.coarse.up, self.coarse.decoder, reversed(skips[:-1]), strict=True
        ):
            feature = block(torch.cat((up(feature), skip), dim=1))

        return self.coarse.head(feature)

    def forward(self, image, prior, support):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or prior.shape != image.shape
            or support.shape != image.shape[:1] + (1,) + image.shape[2:]
            or min(image.shape[2:]) < 8
        ):
            raise ValueError(
                "Shadow inference needs RGB, same-size prior and B1HW support"
            )

        coarse_hw = (320, 224)
        coarse_image = F.interpolate(
            image, coarse_hw, mode="bilinear", align_corners=False
        )
        coarse_prior = F.interpolate(
            prior, coarse_hw, mode="bilinear", align_corners=False
        )
        coarse_support = F.interpolate(
            support, coarse_hw, mode="bilinear", align_corners=False
        )
        base = (
            to_srgb(coarse_prior)
            if self.config.correction_space == "encoded"
            else coarse_prior
        )
        logits = self._coarse_logits(coarse_image, coarse_prior, coarse_support)
        global_field = base * torch.exp(np.log(4.0) * torch.tanh(logits))
        global_field = F.interpolate(
            global_field, image.shape[2:], mode="bilinear", align_corners=False
        ).clamp(self.config.minimum_field, 1.0)
        local_prior = (
            to_srgb(prior) if self.config.correction_space == "encoded" else prior
        )
        high_pass = image - F.avg_pool2d(image, 5, stride=1, padding=2)
        features = torch.cat(
            (image, global_field, local_prior, support, high_pass), dim=1
        )
        features = self.detail(F.relu(self.detail_input(features)))
        residual = np.log(4.0) * torch.tanh(self.detail_head(features))
        return (global_field * torch.exp(residual)).clamp(
            self.config.minimum_field, 1.0
        )


def corrected_shadow_pixels(image, field, config):
    encoded = config.correction_space == "encoded"
    observed = image if encoded else to_linear(image)
    white = (
        config.paper_white if encoded else ((config.paper_white + 0.055) / 1.055) ** 2.4
    )
    gain = (white / field.clamp_min(config.minimum_field)).clamp(max=config.max_gain)
    corrected = (observed * gain).clamp(0, 1)
    return (corrected if encoded else to_srgb(corrected)), gain


def shadow_prior(image, valid):
    # Keep the measured cap-8 envelope as an input; the network may repair its
    # unsupported regions. Confidence is a feature, not a hard output gate.
    return envelope_prior(
        image, valid, LightingModelConfig(architecture="residual-envelope")
    )


def _masked_mean(values, mask):
    weight = mask[:, None].to(values.dtype)
    return (values * weight).sum() / (values.shape[1] * weight.sum()).clamp_min(1)


def shadow_field_loss(field, image, target, valid, paper, boundary, config):
    if (
        field.shape != image.shape
        or target.shape != image.shape
        or image.ndim != 4
        or image.shape[1] != 3
        or any(
            mask.shape != image.shape[:1] + image.shape[2:]
            for mask in (valid, paper, boundary)
        )
    ):
        raise ValueError("Shadow loss requires matching RGB fields and BHW masks")

    encoded = config.correction_space == "encoded"
    observed = image if encoded else to_linear(image)
    reference = target if encoded else to_linear(target)
    white = (
        config.paper_white if encoded else ((config.paper_white + 0.055) / 1.055) ** 2.4
    )
    truth = (white * observed / reference.clamp_min(1e-5)).clamp(
        config.minimum_field, 1.0
    )
    field_mask = valid & (target.amin(dim=1) > 0.02)
    log_difference = field.clamp_min(config.minimum_field).log() - truth.log()
    field_loss = _masked_mean(log_difference.abs(), field_mask)
    corrected, _ = corrected_shadow_pixels(image, field, config)
    absolute_error = (corrected - target).abs()
    ink = valid & ~paper
    texture_loss = 0.5 * _masked_mean(absolute_error, valid & paper)
    texture_loss = texture_loss + 0.5 * _masked_mean(absolute_error, ink)
    boundary_loss = _masked_mean(absolute_error, valid & boundary)
    gradient_loss = field.sum() * 0
    texture_gradient = field.sum() * 0

    for axis in (2, 3):
        first, second = [slice(None)] * 4, [slice(None)] * 4
        first[axis], second[axis] = slice(None, -1), slice(1, None)
        present = (
            field_mask[tuple(first[:1] + first[2:])]
            & field_mask[tuple(second[:1] + second[2:])]
        )
        delta = log_difference[tuple(second)] - log_difference[tuple(first)]
        gradient_loss = gradient_loss + _masked_mean(delta.abs(), present)
        error_gradient = (corrected - target)[tuple(second)] - (corrected - target)[
            tuple(first)
        ]
        texture_gradient = texture_gradient + _masked_mean(
            error_gradient.abs(), present
        )

    total = 0.5 * field_loss + 3.0 * texture_loss + boundary_loss
    total = total + 0.25 * gradient_loss + texture_gradient
    return total, {
        "total": float(total.detach()),
        "log_field": float(field_loss.detach()),
        "balanced_texture": float(texture_loss.detach()),
        "shadow_boundary": float(boundary_loss.detach()),
        "field_gradient": float(gradient_loss.detach()),
        "texture_gradient": float(texture_gradient.detach()),
    }


def save_shadow_checkpoint(path, model, metadata):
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


def load_shadow_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an explicit two-scale shadow-field checkpoint")

    model = ShadowFieldUNet(ShadowFieldConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def evaluate_shadow_model(model, dataset):
    previous = model.training
    model.eval()
    device = next(model.parameters()).device
    records = []

    with torch.no_grad():
        for index in range(len(dataset)):
            for domain in DOMAINS:
                image, target, valid, blank, _ = dataset.pair(index, domain=domain)
                tensor = torch.from_numpy(
                    np.ascontiguousarray(image.transpose(2, 0, 1))
                )[None].to(device)
                present = torch.from_numpy(valid)[None].to(device)
                prior, support = shadow_prior(tensor, present)
                field = model(tensor, prior, support)
                corrected, _ = corrected_shadow_pixels(tensor, field, model.config)
                result = corrected[0].cpu().numpy().transpose(1, 2, 0)
                records.append(
                    {
                        "id": dataset.entries[index]["id"],
                        "domain": domain,
                        "methods": {
                            "two_scale": shadow_metrics(result, target, valid, blank)
                        },
                    }
                )

    model.train(previous)
    summary = summarize_shadow_records(records)
    domain_scores = []

    for domain in DOMAINS:
        regions = summary[domain]["two_scale"]
        domain_scores.append(
            float(
                np.mean(
                    [
                        regions[name]["mae"]
                        for name in (
                            "all",
                            "ink",
                            "colored_ink",
                            "shadow_paper",
                            "shadow_boundary",
                        )
                        if regions[name]["mae"] is not None
                    ]
                )
            )
        )

    return {
        "summary": summary,
        "worst_balanced_mae": max(domain_scores),
        "per_sample": records,
    }


def train_shadow_model(
    manifest_path,
    initial_path,
    output,
    *,
    config=ShadowFieldConfig(),
    steps=4000,
    batch_size=4,
    seed=79,
    evaluation_interval=500,
):
    if min(steps, batch_size, evaluation_interval) < 1:
        raise ValueError(
            "Shadow training steps, batch size and interval must be positive"
        )

    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Shadow experiments require a fresh output directory")

    # Data-source and split validation occurs before runtime or optimizer use.
    train_data = ShadowPairs(manifest_path, "train", seed=seed)
    validation_data = ShadowPairs(manifest_path, "validation", seed=seed)
    initial, initial_metadata = load_lighting_checkpoint(initial_path)
    protocol = json.loads((Path(manifest_path).parent / "protocol.json").read_text())

    if (
        initial_metadata.get("training_sources") != ["uvdoc-raw"]
        or initial_metadata.get("manifest_sha256")
        != protocol.get("parent_manifest_sha256")
        or initial.config.architecture != "residual-envelope"
        or initial.config.channels != config.channels
    ):
        raise ValueError(
            "Initialization must match the UVDoc-only parent manifest and U-Net"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Shadow training requires CUDA; no CPU fallback")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    np.random.seed(seed)
    random.seed(seed)
    model = ShadowFieldUNet(config)
    model.coarse.load_state_dict(initial.state_dict(), strict=True)
    model.cuda()
    coarse_parameters = list(model.coarse.parameters())
    detail_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("coarse.")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": coarse_parameters, "lr": 0.0001},
            {"params": detail_parameters, "lr": 0.001},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00001
    )
    loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=True,
    )
    iterator = iter(loader)
    metadata = {
        "schema": SCHEMA,
        "training_sources": ["uvdoc-raw"],
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "parent_manifest_sha256": protocol["parent_manifest_sha256"],
        "initial_checkpoint_sha256": hashlib.sha256(
            Path(initial_path).read_bytes()
        ).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "illumination_shadow.py",
                "illumination_shadow_data.py",
                "illumination_model.py",
                "illumination.py",
            )
        },
        "train_geometries": sorted(item["geometry_id"] for item in train_data.entries),
        "validation_geometries": sorted(
            item["geometry_id"] for item in validation_data.entries
        ),
        "train_textures": sorted(item["name"] for item in train_data.texture_entries),
        "validation_textures": sorted(
            item["name"] for item in validation_data.texture_entries
        ),
        "selection": "max across linear/encoded domains of mean all/ink/color/shadow/boundary MAE",
        "training_domains": list(DOMAINS),
        "config": asdict(config),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "device_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    started = time.perf_counter()
    best_score, best_step, best_validation = float("inf"), 0, None

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            image = batch["image"].cuda(non_blocking=True)
            target = batch["target"].cuda(non_blocking=True)
            valid = batch["valid"].cuda(non_blocking=True)
            prior, support = shadow_prior(image, valid)
            optimizer.zero_grad(set_to_none=True)
            field = model(image, prior, support)
            loss, values = shadow_field_loss(
                field,
                image,
                target,
                valid,
                batch["paper"].cuda(),
                batch["boundary"].cuda(),
                config,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite shadow loss at step {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **values}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % evaluation_interval == 0 or step == steps:
                evaluation = evaluate_shadow_model(model, validation_data)
                write_json(output / f"validation-{step}.json", evaluation)
                score = evaluation["worst_balanced_mae"]
                print(
                    json.dumps({"step": step, "worst_balanced_mae": score}), flush=True
                )

                if score < best_score:
                    best_score, best_step, best_validation = score, step, evaluation
                    save_shadow_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

    save_shadow_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
    report = {
        **metadata,
        "duration_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "best_step": best_step,
        "best_validation": best_validation,
    }
    write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--initial-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--correction-space", choices=DOMAINS, default="linear")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--evaluation-interval", type=int, default=500)
    arguments = parser.parse_args()
    config = ShadowFieldConfig(
        correction_space=arguments.correction_space,
        max_gain=8 if arguments.correction_space == "encoded" else 32,
    )
    report = train_shadow_model(
        arguments.manifest,
        arguments.initial_checkpoint,
        arguments.output,
        config=config,
        steps=arguments.steps,
        batch_size=arguments.batch_size,
        evaluation_interval=arguments.evaluation_interval,
    )
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "best_validation"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
