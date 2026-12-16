"""Reproduce the foreground-mask training phases using only rendered documents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

import synthetic_documents as documents


EDGE = 224


@dataclass(frozen=True)
class Phase:
    count: int
    seed: int
    renderer_size: tuple[int, int]
    clutter: tuple[float, ...]
    selected_epoch: int
    schedule_epochs: int
    learning_rate: float
    final_learning_rate: float
    weight_decay: float
    order_seed: int
    appearance_augmentations: bool


INITIAL = Phase(3072, 93723811, (360, 840), (0., .38, .72, 1.),
                7, 16, .0014, .0001, .005, 41322, True)
FOREGROUND = Phase(1536, 6789237, (350, 850), (.28, .72, .95, 1.),
                   4, 5, .00048, .00008, .006, 35843, False)


class Block(nn.Sequential):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.SiLU(),
        )


class Subject(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(Block(3, 16, stride=2), Block(16, 16))
        self.low = nn.Sequential(Block(16, 24, stride=2), Block(24, 24))
        self.mid = nn.Sequential(Block(24, 32, stride=2), Block(32, 32))
        self.high = nn.Sequential(Block(32, 48, stride=2), Block(48, 48), Block(48, 48))
        self.global_context = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(48, 48, 1), nn.SiLU())
        self.mix1 = nn.Sequential(Block(80, 32), Block(32, 32))
        self.mix2 = nn.Sequential(Block(56, 24), Block(24, 24))
        self.mix3 = nn.Sequential(Block(40, 20), Block(20, 16))
        self.logits = nn.Conv2d(16, 1, 1)

    @staticmethod
    def up(sample, reference):
        return F.interpolate(sample, size=reference.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, image):
        fine = self.stem(image)
        intermediate = self.low(fine)
        coarse = self.mid(intermediate)
        global_features = self.high(coarse)
        global_features = global_features + self.global_context(global_features)
        coarse = self.mix1(torch.cat((coarse, self.up(global_features, coarse)), 1))
        intermediate = self.mix2(torch.cat((intermediate, self.up(coarse, intermediate)), 1))
        fine = self.mix3(torch.cat((fine, self.up(intermediate, fine)), 1))
        return self.up(self.logits(fine), image)


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, rgb):
        estimate = self.model(F.avg_pool2d(rgb, 2)).sigmoid()
        return F.interpolate(estimate, size=(448, 448), mode="bilinear", align_corners=False)


def encode(document):
    rgb = cv.cvtColor(cv.resize(document.photo, (448, 448), interpolation=cv.INTER_LINEAR),
                      cv.COLOR_BGR2RGB)
    rgb = cv.resize(cv.GaussianBlur(rgb, (15, 15), 0), (EDGE, EDGE), interpolation=cv.INTER_LINEAR)
    target = cv.resize(np.float32(document.paper), (EDGE, EDGE), interpolation=cv.INTER_AREA)
    return np.dstack((rgb, np.uint8(np.round(255 * target))))


def make_samples(phase, workers):
    rng = np.random.default_rng(phase.seed)
    factors = (documents.FOLDS, tuple(documents.FORMATS), documents.BACKGROUNDS,
               documents.CAMERAS, documents.LAYOUTS, phase.clutter)
    assignments = [rng.permutation(np.arange(phase.count) % len(factor)) for factor in factors]
    samples = np.empty((phase.count, EDGE, EDGE, 4), dtype=np.uint8)

    def render(index):
        fold, paper, surface, camera, layout, clutter = [
            factor[choices[index]] for factor, choices in zip(factors, assignments, strict=True)
        ]
        config = dict(documents.DEFAULTS, folds=[fold], formats=[paper], backgrounds=[surface],
                      cameras=[camera], layouts=[layout], long_edge=phase.renderer_size,
                      clutter=clutter)
        for retry in range(5):
            try:
                document = documents.render(phase.seed, "train", index + retry * phase.count,
                                            config, grid_shape=(5, 5))
                return encode(document)
            except ValueError as error:
                if not str(error).startswith(("Inverse projection did not converge",
                                              "Could not project a visible sheet")):
                    raise
        raise RuntimeError(f"Could not render training page {index} for seed {phase.seed}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, sample in enumerate(pool.map(render, range(phase.count))):
            samples[i] = sample
    return samples


def segmentation_loss(logits, expected):
    probability = logits.sigmoid()
    outer = F.max_pool2d(expected, 9, stride=1, padding=4)
    inner = -F.max_pool2d(-expected, 9, stride=1, padding=4)
    weights = 1 + 3 * (outer - inner)
    cross_entropy = F.binary_cross_entropy_with_logits(logits, expected, weight=weights)
    overlap = (probability * expected).sum(dim=(1, 2, 3))
    total = (probability + expected).sum(dim=(1, 2, 3))
    dice = (1 - (2 * overlap + 1) / (total + 1)).mean()
    return cross_entropy + .65 * dice


def train(model, phase, workers):
    samples = make_samples(phase, workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=phase.learning_rate,
                                  weight_decay=phase.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, phase.schedule_epochs, eta_min=phase.final_learning_rate,
    )
    rng = np.random.default_rng(phase.order_seed)
    model.train()
    for epoch in range(phase.selected_epoch):
        order = rng.permutation(len(samples))
        for offset in range(0, len(order), 12):
            data = samples[order[offset:offset + 12]].transpose(0, 3, 1, 2).copy()
            batch = torch.from_numpy(data).float() / 255.
            x, y = batch[:, :3].contiguous(), batch[:, 3:].contiguous()
            if rng.random() < .5:
                x, y = x.flip(3), y.flip(3)
            if phase.appearance_augmentations:
                if rng.random() < .12:
                    x, y = x.flip(2), y.flip(2)
                gain = float(rng.uniform(.85, 1.15))
                bias = float(rng.uniform(-.06, .06))
                x = (x * gain + bias).clamp(0, 1)
            error = segmentation_loss(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            optimizer.step()
        schedule.step()
        print(f"Seed {phase.seed}, epoch {epoch + 1}/{phase.selected_epoch}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--render-workers", type=int, default=3)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(32181)
    model = Subject()
    train(model, INITIAL, args.render_workers)
    torch.manual_seed(23577)
    foreground = Subject()
    foreground.load_state_dict(model.state_dict())
    train(foreground, FOREGROUND, args.render_workers)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".partial.onnx")
    torch.onnx.export(Export(foreground).eval(), torch.zeros((1, 3, 448, 448)), str(temporary),
                      input_names=["rgb"], output_names=["paper"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(temporary))
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
