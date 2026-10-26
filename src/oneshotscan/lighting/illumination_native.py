"""Native-detail lighting refinement with a frozen global shadow predictor."""

import argparse
from dataclasses import asdict, dataclass, fields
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
from oneshotscan.lighting.illumination_model import LightingBlock
from oneshotscan.lighting.illumination_shadow import (
    ShadowFieldConfig,
    ShadowFieldUNet,
    evaluate_shadow_model,
    load_shadow_checkpoint,
    shadow_field_loss,
    shadow_prior,
)
from oneshotscan.lighting.illumination_shadow_data import ShadowPairs


SCHEMA = "flatscan-native-shadow-field-v3"


@dataclass(frozen=True)
class NativeShadowConfig(ShadowFieldConfig):
    refiner_channels: int = 12

    def __post_init__(self):
        super().__post_init__()

        if (
            not isinstance(self.refiner_channels, int)
            or isinstance(self.refiner_channels, bool)
            or not 4 <= self.refiner_channels <= 24
        ):
            raise ValueError("Native refiner width must be an integer from 4 to 24")


class NativeShadowUNet(nn.Module):
    """Refine a lighting field at source resolution; never decode RGB texture."""

    def __init__(self, config=NativeShadowConfig()):
        super().__init__()
        self.config = config
        parent_config = ShadowFieldConfig(
            **{
                field.name: getattr(config, field.name)
                for field in fields(ShadowFieldConfig)
            }
        )
        self.parent = ShadowFieldUNet(parent_config)
        self.parent.requires_grad_(False)
        width = config.refiner_channels
        widths = (width, 2 * width, 4 * width, 6 * width)
        self.encoder = nn.ModuleList(
            [
                LightingBlock(16 if index == 0 else widths[index - 1], channels)
                for index, channels in enumerate(widths)
            ]
        )
        self.up = nn.ModuleList(
            [
                nn.ConvTranspose2d(widths[index], widths[index - 1], 2, stride=2)
                for index in (3, 2, 1)
            ]
        )
        self.decoder = nn.ModuleList(
            [
                LightingBlock(2 * widths[index - 1], widths[index - 1])
                for index in (3, 2, 1)
            ]
        )
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    @staticmethod
    def local_envelopes(image):
        """Observed color-aware paper cues at several stroke/shadow widths."""
        envelopes = []

        with torch.no_grad():
            for kernel in (3, 7, 15):
                radius = kernel // 2
                padded = F.pad(image, (radius,) * 4, mode="replicate")
                expanded = F.max_pool2d(padded, kernel, stride=1)
                padded = F.pad(expanded, (radius,) * 4, mode="replicate")
                envelopes.append(-F.max_pool2d(-padded, kernel, stride=1))

        return torch.cat(envelopes, dim=1)

    def forward(self, image, prior, support):
        if image.ndim != 4 or any(size % 8 for size in image.shape[2:]):
            raise ValueError("Native shadow inputs need spatial multiples of eight")

        with torch.no_grad():
            base = self.parent(image, prior, support)
            envelopes = self.local_envelopes(image)

        feature = torch.cat((image, base, envelopes, support), dim=1)
        skips = []

        for index, block in enumerate(self.encoder):
            if index:
                feature = F.avg_pool2d(feature, 2)

            feature = block(feature)
            skips.append(feature)

        for up, block, skip in zip(
            self.up, self.decoder, reversed(skips[:-1]), strict=True
        ):
            feature = block(torch.cat((up(feature), skip), dim=1))

        residual = np.log(2.0) * torch.tanh(self.head(feature))
        return (base * torch.exp(residual)).clamp(self.config.minimum_field, 1)


def save_native_checkpoint(path, model, metadata):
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


def load_native_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an explicit native-detail shadow checkpoint")

    model = NativeShadowUNet(NativeShadowConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def train_native_model(
    manifest,
    initial,
    output,
    *,
    steps=4000,
    batch_size=2,
    evaluation_interval=500,
    seed=83,
):
    if min(steps, batch_size, evaluation_interval) < 1:
        raise ValueError("Training steps, batch size and interval must be positive")

    manifest, initial, output = Path(manifest), Path(initial), Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Native detail training requires a fresh output")

    # Source/family validation precedes CUDA allocation and every optimizer step.
    training = ShadowPairs(manifest, "train", seed=seed)
    validation = ShadowPairs(manifest, "validation", seed=seed)
    parent, parent_metadata = load_shadow_checkpoint(initial)
    protocol = json.loads((manifest.parent / "protocol.json").read_text())

    if (
        parent_metadata.get("training_sources") != ["uvdoc-raw"]
        or parent_metadata.get("parent_manifest_sha256")
        != protocol.get("parent_manifest_sha256")
        or training.blank[0].shape[:2] != (896, 624)
    ):
        raise ValueError(
            "Native refinement requires matched UVDoc-only 896x624 references"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Native-detail training requires CUDA; no CPU fallback")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    np.random.seed(seed)
    random.seed(seed)
    model = NativeShadowUNet(NativeShadowConfig(**asdict(parent.config))).cuda()
    model.parent.load_state_dict(parent.state_dict(), strict=True)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=0.0005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00002
    )
    loader = DataLoader(
        training,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    metadata = {
        "schema": SCHEMA,
        "training_sources": ["uvdoc-raw"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "parent_manifest_sha256": protocol["parent_manifest_sha256"],
        "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_geometries": sorted(item["geometry_id"] for item in training.entries),
        "validation_geometries": sorted(
            item["geometry_id"] for item in validation.entries
        ),
        "train_textures": sorted(item["name"] for item in training.texture_entries),
        "validation_textures": sorted(
            item["name"] for item in validation.texture_entries
        ),
        "selection": "max across linear/encoded domains of mean all/ink/color/shadow/boundary MAE",
        "config": asdict(model.config),
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "device_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "reference_hw": [896, 624],
        "parent_weights_frozen": True,
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    initial_validation = evaluate_shadow_model(model, validation)
    write_json(output / "initial-validation.json", initial_validation)
    best_score = initial_validation["worst_balanced_mae"]
    best_step, best_validation = 0, initial_validation
    save_native_checkpoint(output / "best.pt", model, {**metadata, "step": 0})
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            image, target = batch["image"].cuda(), batch["target"].cuda()
            valid = batch["valid"].cuda()
            prior, support = shadow_prior(image, valid)
            optimizer.zero_grad(set_to_none=True)
            loss, values = shadow_field_loss(
                model(image, prior, support),
                image,
                target,
                valid,
                batch["paper"].cuda(),
                batch["boundary"].cuda(),
                model.config,
            )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite native shadow loss at step {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, **values}
                log.write(json.dumps(record, allow_nan=False) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % evaluation_interval == 0 or step == steps:
                evaluation = evaluate_shadow_model(model, validation)
                write_json(output / f"validation-{step}.json", evaluation)
                score = evaluation["worst_balanced_mae"]
                print(
                    json.dumps({"step": step, "worst_balanced_mae": score}), flush=True
                )

                if score < best_score:
                    best_score, best_step, best_validation = score, step, evaluation
                    save_native_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

    save_native_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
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
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--evaluation-interval", type=int, default=500)
    arguments = parser.parse_args()
    report = train_native_model(
        arguments.manifest,
        arguments.initial_checkpoint,
        arguments.output,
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
