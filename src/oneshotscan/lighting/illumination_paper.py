"""Paper-aware lighting fields that retain observed high-frequency shadows."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination_native import (
    NativeShadowConfig,
    NativeShadowUNet,
    load_native_checkpoint,
)
from oneshotscan.lighting.illumination_shadow import (
    shadow_prior,
    corrected_shadow_pixels,
)
from oneshotscan.lighting.illumination_shadow_data import (
    ShadowPairs,
    summarize_shadow_records,
    shadow_metrics,
)


SCHEMA = "flatscan-paper-aware-shadow-v4"


@dataclass(frozen=True)
class PaperShadowConfig(NativeShadowConfig):
    correction_space: str = "encoded"
    max_gain: float = 8.0
    paper_threshold: float = 0.995
    minimum_reflectance_ratio: float = 0.5

    def __post_init__(self):
        super().__post_init__()

        if (
            self.correction_space != "encoded"
            or not np.isfinite(self.paper_threshold)
            or not 0.5 < self.paper_threshold < 1
            or not np.isfinite(self.minimum_reflectance_ratio)
            or not 0 < self.minimum_reflectance_ratio < 1
        ):
            raise ValueError(
                "Paper fields require encoded RGB and finite probability/reflectance guards"
            )


class PaperAwareShadowUNet(nn.Module):
    """Estimate paper probability; use source samples only where ink is unlikely."""

    def __init__(self, config=PaperShadowConfig()):
        super().__init__()
        self.config = config
        native_config = NativeShadowConfig(
            **{
                key: value
                for key, value in asdict(config).items()
                if key not in {"paper_threshold", "minimum_reflectance_ratio"}
            }
        )
        self.background = NativeShadowUNet(native_config)
        self.background.requires_grad_(False)
        detector = NativeShadowUNet(native_config)
        self.encoder, self.up, self.decoder = (
            detector.encoder,
            detector.up,
            detector.decoder,
        )
        self.head = nn.Conv2d(config.refiner_channels, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, 1.0)

    def train(self, mode=True):
        super().train(mode)
        self.background.eval()
        return self

    def predict_fields(self, image, prior, support):
        if (
            image.ndim != 4
            or image.shape[1] != 3
            or min(image.shape[2:]) < 8
            or any(size % 8 for size in image.shape[2:])
            or prior.shape != image.shape
            or support.shape != image.shape[:1] + (1,) + image.shape[2:]
        ):
            raise ValueError(
                "Paper fields need RGB/prior and B1HW support at multiples of eight"
            )

        with torch.no_grad():
            base = self.background(image, prior, support)
            envelopes = NativeShadowUNet.local_envelopes(image)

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

        logits = self.head(feature)
        probability = torch.sigmoid(logits)
        reflectance = image / base.clamp_min(self.config.minimum_field)
        neutral = (
            reflectance.amax(dim=1, keepdim=True)
            - reflectance.amin(dim=1, keepdim=True)
        ) < 0.15
        bright = (
            reflectance.amin(dim=1, keepdim=True)
            > self.config.minimum_reflectance_ratio
        )
        selected = (probability >= self.config.paper_threshold) & bright & neutral
        field = torch.where(selected, image.clamp_min(self.config.minimum_field), base)
        return field, logits, selected

    def forward(self, image, prior, support):
        return self.predict_fields(image, prior, support)[0]


def paper_labels(target):
    neutral = target.amax(dim=1) - target.amin(dim=1) < 0.035
    return (target.amin(dim=1) >= 0.92) & neutral


def segmentation_loss(logits, target, valid):
    if (
        target.ndim != 4
        or target.shape[1] != 3
        or logits.shape != (target.shape[0], 1, *target.shape[2:])
        or valid.shape != target.shape[:1] + target.shape[2:]
        or valid.dtype != torch.bool
        or not torch.isfinite(target).all()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError(
            "Paper segmentation needs B1HW logits, RGB targets and BHW masks"
        )

    labels = paper_labels(target)
    pixel_loss = F.binary_cross_entropy_with_logits(
        logits[:, 0], labels.float(), reduction="none"
    )
    # Penalize false paper predictions on print more than missed paper pixels.
    weight = torch.where(labels, 1.0, 8.0) * valid
    return (pixel_loss * weight).sum() / weight.sum().clamp_min(1)


def evaluate_paper_model(model, dataset):
    model.eval()
    records = []
    confusion = {
        domain: {
            "selected": 0,
            "false_paper": 0,
            "paper": 0,
            "correct_paper": 0,
            "ink": 0,
            "falsely_selected_ink": 0,
        }
        for domain in ("encoded", "linear")
    }
    device = next(model.parameters()).device

    with torch.no_grad():
        for domain in ("encoded", "linear"):
            for index in range(len(dataset)):
                image, target, valid, blank, _ = dataset.pair(index, domain=domain)
                tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())[None].to(
                    device
                )
                present = torch.from_numpy(valid)[None].to(device)
                prior, support = shadow_prior(tensor, present)
                field, logits, selected = model.predict_fields(tensor, prior, support)
                corrected, _ = corrected_shadow_pixels(tensor, field, model.config)
                corrected = corrected[0].cpu().numpy().transpose(1, 2, 0)
                records.append(
                    {
                        "id": dataset.entries[index]["id"],
                        "domain": domain,
                        "methods": {
                            "paper_aware": shadow_metrics(
                                corrected, target, valid, blank
                            )
                        },
                    }
                )
                target_tensor = torch.from_numpy(target.transpose(2, 0, 1).copy())[
                    None
                ].to(device)
                labels = paper_labels(target_tensor)[0].cpu().numpy()
                selected = selected[0, 0].cpu().numpy() & valid
                ink = valid & (target.mean(axis=-1) < 0.7)
                result = confusion[domain]
                result["selected"] += int(selected.sum())
                result["false_paper"] += int((selected & ~labels).sum())
                result["paper"] += int((labels & valid).sum())
                result["correct_paper"] += int((selected & labels).sum())
                result["ink"] += int(ink.sum())
                result["falsely_selected_ink"] += int((selected & ink).sum())

    summary = summarize_shadow_records(records)
    score = max(
        np.mean(
            [
                summary[domain]["paper_aware"][region]["mae"]
                for region in (
                    "all",
                    "ink",
                    "colored_ink",
                    "shadow_paper",
                    "shadow_boundary",
                )
            ]
        )
        for domain in summary
    )
    ink_false_rate = max(
        item["falsely_selected_ink"] / max(1, item["ink"])
        for item in confusion.values()
    )
    return {
        "summary": summary,
        "paper_classification": confusion,
        "worst_balanced_mae": float(score),
        "maximum_ink_false_paper_fraction": ink_false_rate,
        "ink_safety_gate": "pass" if ink_false_rate <= 0.001 else "fail",
    }


def save_paper_checkpoint(path, model, metadata):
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


def load_paper_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected a paper-aware shadow checkpoint")

    model = PaperAwareShadowUNet(PaperShadowConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def train_paper_model(
    manifest, initial, output, *, steps=3000, batch_size=2, interval=500
):
    if min(steps, batch_size, interval) < 1:
        raise ValueError("Training budgets must be positive")

    manifest, initial, output = Path(manifest), Path(initial), Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Paper-aware training needs a fresh directory")

    training = ShadowPairs(manifest, "train", seed=89)
    validation = ShadowPairs(manifest, "validation", seed=89)
    background, parent_metadata = load_native_checkpoint(initial)

    if (
        parent_metadata.get("training_sources") != ["uvdoc-raw"]
        or parent_metadata.get("manifest_sha256")
        != hashlib.sha256(manifest.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Paper-aware initialization requires the same UVDoc-only manifest"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("Paper-aware training requires CUDA; no CPU fallback")

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.manual_seed(89)
    torch.cuda.manual_seed_all(89)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.6)
    torch.cuda.reset_peak_memory_stats()
    model = PaperAwareShadowUNet(PaperShadowConfig(**asdict(background.config))).cuda()
    model.background.load_state_dict(background.state_dict(), strict=True)

    for destination, source in (
        (model.encoder, background.encoder),
        (model.up, background.up),
        (model.decoder, background.decoder),
    ):
        destination.load_state_dict(source.state_dict(), strict=True)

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
        generator=torch.Generator().manual_seed(89),
    )
    iterator = iter(loader)
    metadata = {
        "schema": SCHEMA,
        "training_sources": ["uvdoc-raw"],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "steps": steps,
        "batch_size": batch_size,
        "seed": 89,
        "device_name": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "config": asdict(model.config),
        "selection": "minimum worst balanced development MAE subject to ink false-paper <=0.001",
        "train_geometries": parent_metadata["train_geometries"],
        "validation_geometries": parent_metadata["validation_geometries"],
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    initial_validation = evaluate_paper_model(model, validation)
    write_json(output / "initial-validation.json", initial_validation)
    best_score = initial_validation["worst_balanced_mae"]
    best_step, best_validation = 0, initial_validation
    save_paper_checkpoint(output / "best.pt", model, {**metadata, "step": 0})
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            image, target, valid = (
                batch["image"].cuda(),
                batch["target"].cuda(),
                batch["valid"].cuda(),
            )
            prior, support = shadow_prior(image, valid)
            optimizer.zero_grad(set_to_none=True)
            _, logits, _ = model.predict_fields(image, prior, support)
            loss = segmentation_loss(logits, target, valid)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite segmentation loss at step {step}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                item = {"step": step, "segmentation_loss": float(loss.detach())}
                log.write(json.dumps(item) + "\n")
                log.flush()
                print(json.dumps(item), flush=True)

            if step % interval == 0 or step == steps:
                evaluation = evaluate_paper_model(model, validation)
                write_json(output / f"validation-{step}.json", evaluation)
                print(
                    json.dumps(
                        {
                            "step": step,
                            "score": evaluation["worst_balanced_mae"],
                            "ink_safety_gate": evaluation["ink_safety_gate"],
                        }
                    ),
                    flush=True,
                )

                if (
                    evaluation["ink_safety_gate"] == "pass"
                    and evaluation["worst_balanced_mae"] < best_score
                ):
                    best_score, best_step, best_validation = (
                        evaluation["worst_balanced_mae"],
                        step,
                        evaluation,
                    )
                    save_paper_checkpoint(
                        output / "best.pt", model, {**metadata, "step": step}
                    )

    save_paper_checkpoint(output / "last.pt", model, {**metadata, "step": steps})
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
    parser.add_argument("--steps", type=int, default=3000)
    arguments = parser.parse_args()
    print(
        json.dumps(
            train_paper_model(
                arguments.manifest,
                arguments.initial_checkpoint,
                arguments.output,
                steps=arguments.steps,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
