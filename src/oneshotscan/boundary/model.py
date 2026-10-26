"""Model 1: a compact RGB-only page silhouette predictor."""

import argparse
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
from oneshotscan.data.rgb_data import INPUT_HW, RGBPages


SCHEMA = "oneshotscan-rgb-boundary-v1"


class BoundaryBlock(nn.Module):
    def __init__(self, source, destination):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(source, destination, 3, padding=1, bias=False),
            nn.BatchNorm2d(destination),
            nn.ReLU6(),
            nn.Conv2d(
                destination, destination, 3, padding=1, groups=destination, bias=False
            ),
            nn.BatchNorm2d(destination),
            nn.ReLU6(),
        )

    def forward(self, image):
        return self.layers(image)


class BoundaryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(
            [
                BoundaryBlock(3, 16),
                BoundaryBlock(16, 24),
                BoundaryBlock(24, 48),
                BoundaryBlock(48, 64),
            ]
        )
        self.decoder = nn.ModuleList(
            [
                BoundaryBlock(64 + 48, 48),
                BoundaryBlock(48 + 24, 24),
                BoundaryBlock(24 + 16, 16),
            ]
        )
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, image):
        skips = []
        feature = image

        for index, block in enumerate(self.encoder):
            if index:
                feature = F.avg_pool2d(feature, 2)

            feature = block(feature)
            skips.append(feature)

        for block, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            feature = F.interpolate(
                feature, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            feature = block(torch.cat((feature, skip), dim=1))

        return self.output(feature)


def boundary_loss(logits, target):
    if logits.shape != target.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Boundary supervision needs equal B1HW tensors")

    probability = torch.sigmoid(logits)
    intersection = (probability * target).sum(dim=(1, 2, 3))
    denominator = (probability + target).sum(dim=(1, 2, 3))
    dice = 1 - ((2 * intersection + 1) / (denominator + 1)).mean()
    target_gradient = F.max_pool2d(target, 5, 1, 2) + F.max_pool2d(-target, 5, 1, 2)
    weight = 1 + 4 * target_gradient
    segmentation = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (segmentation * weight).mean() + dice


def contour_corners(contour):
    """Return image-oriented TL/TR/BR/BL corners without a paper-format prior."""
    contour = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    perimeter = cv2.arcLength(contour, True)
    candidates = []

    for fraction in (0.005, 0.01, 0.02, 0.03, 0.05):
        polygon = cv2.approxPolyDP(contour, fraction * perimeter, True)[:, 0]

        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            candidates.append(polygon)

    if candidates:
        corners = candidates[0]
    else:
        corners = cv2.boxPoints(cv2.minAreaRect(contour))

    center = corners.mean(axis=0)
    order = np.argsort(np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0]))
    corners = corners[order]
    first = int(np.argmin(corners.sum(axis=1)))
    corners = np.roll(corners, -first, axis=0)
    return corners.astype(np.float64)


def predict_boundary(model, image):
    from oneshotscan.geometry.resample import as_float_image

    image = as_float_image(image)

    if image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 32:
        raise ValueError("Boundary prediction requires an ordinary RGB photograph")

    resized = cv2.resize(image, INPUT_HW[::-1], interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy())[None]
    tensor = tensor.to(next(model.parameters()).device)
    model.eval()

    with torch.no_grad():
        small = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    probability = cv2.resize(small, image.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    selected = (probability >= 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    if not contours:
        raise ValueError("The RGB boundary model found no page")

    contour = max(contours, key=cv2.contourArea)
    mask = np.zeros(selected.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)

    if mask.mean() < 0.03:
        raise ValueError("The predicted page is too small to scan reliably")

    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError("The page boundary reaches the photo edge")

    return {
        "mask": mask.astype(bool),
        "probability": probability,
        "contour_xy": contour[:, 0].astype(float),
        "corners_xy": contour_corners(contour),
        "confidence": float(probability[mask > 0].mean()),
        "source": "learned boundary from this RGB photo",
    }


def load_boundary_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    if checkpoint.get("schema") != SCHEMA:
        raise ValueError("Expected an oneshotscan RGB boundary checkpoint")

    model = BoundaryNet()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint["metadata"]


def evaluate_boundary(model, dataset):
    model.eval()
    intersection, union, edge_error, count = 0, 0, 0.0, 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=8):
            predicted = torch.sigmoid(model(batch["image"].to(device))) >= 0.5
            target = batch["mask"].to(device) >= 0.5
            intersection += int((predicted & target).sum())
            union += int((predicted | target).sum())

            for first, second in zip(predicted[:, 0], target[:, 0], strict=True):
                first = first.cpu().numpy().astype(np.uint8)
                second = second.cpu().numpy().astype(np.uint8)
                first_edge = first - cv2.erode(first, np.ones((3, 3), np.uint8))
                second_edge = second - cv2.erode(second, np.ones((3, 3), np.uint8))
                distance = cv2.distanceTransform(1 - second_edge, cv2.DIST_L2, 5)
                errors = distance[first_edge > 0]
                edge_error += float(errors.mean()) if len(errors) else 320.0
                count += 1

    return {
        "samples": count,
        "pooled_iou": intersection / max(1, union),
        "mean_predicted_edge_distance_320px": edge_error / max(1, count),
        "scope": "UVDoc RGB compositions; held-out sessions and texture families",
    }


def train_boundary(manifest, output, *, steps=3000):
    output, manifest = Path(output), Path(manifest)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Boundary training requires a fresh output directory")

    if steps < 1 or not torch.cuda.is_available():
        raise ValueError("Boundary training requires a positive budget and CUDA")

    torch.manual_seed(101)
    torch.cuda.manual_seed_all(101)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.6)
    training, validation = RGBPages(manifest, "train"), RGBPages(manifest, "validation")
    model = BoundaryNet().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00005
    )
    loader = DataLoader(
        training,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(101),
    )
    iterator = iter(loader)
    metadata = {
        "training_sources": sorted(
            {entry["source_dataset"] for entry in training.entries}
        ),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "train_geometries": [entry["geometry_id"] for entry in training.entries],
        "validation_geometries": [entry["geometry_id"] for entry in validation.entries],
        "input_hw": list(INPUT_HW),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "steps": steps,
        "device": torch.cuda.get_device_name(),
        "seed": 101,
        "input_contract": "unmarked RGB only",
    }
    output.mkdir(parents=True)
    write_json(output / "configuration.json", metadata)
    best_score, best_step = -1.0, 0
    started = time.perf_counter()

    with (output / "training.jsonl").open("w") as log:
        for step in range(1, steps + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = boundary_loss(model(batch["image"].cuda()), batch["mask"].cuda())

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite RGB boundary loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 100 == 0:
                record = {"step": step, "loss": float(loss.detach())}
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)

            if step % 500 == 0 or step == steps:
                evaluation = evaluate_boundary(model, validation)
                write_json(output / f"validation-{step}.json", evaluation)
                print(json.dumps({"step": step, **evaluation}), flush=True)

                if evaluation["pooled_iou"] > best_score:
                    best_score, best_step = evaluation["pooled_iou"], step
                    torch.save(
                        {
                            "schema": SCHEMA,
                            "state_dict": model.state_dict(),
                            "metadata": {**metadata, "step": step},
                        },
                        output / "best.pt",
                    )

    result = {
        **metadata,
        "best_step": best_step,
        "best_validation_iou": best_score,
        "duration_seconds": time.perf_counter() - started,
    }
    write_json(output / "run.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    arguments = parser.parse_args()
    print(json.dumps(train_boundary(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
