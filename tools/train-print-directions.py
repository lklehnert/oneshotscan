"""Train the auxiliary direction estimator on generated text and graphic patches."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import onnx
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

import synthetic_documents as documents


HEIGHT, WIDTH = 128, 160
ACROSS, DOWN = np.meshgrid(np.arange(WIDTH, dtype=np.float32) - WIDTH / 2,
                           np.arange(HEIGHT, dtype=np.float32) - HEIGHT / 2)
VOCABULARY = documents.WORDS + [
    "Über", "höhe", "ändern", "Ziel", "14.12.", "2026", "Wege", "bisher", "eingeben", "Text",
    "1999", "Zeit", "gestern", "bald", "Systeme", "Muster", "eines", "Jahres",
]
STEPS = 12_500
BATCH = 24


def texture(rng, index, fonts):
    if index % 5 == 4:
        layout = rng.choice(documents.LAYOUTS)
        paper = documents.print_page(rng, .8, layout, 1340)
        return cv.cvtColor(paper, cv.COLOR_BGR2GRAY)
    canvas = Image.new("L", (960, 860), int(rng.integers(210, 255)))
    size = int(rng.integers(20, 41))
    choice = rng.choice(3, p=[.49, .43, .08])
    font = ImageFont.truetype(str(fonts[choice]), size)
    draw = ImageDraw.Draw(canvas)
    baseline = size + 10
    advance = rng.uniform(1.13, 1.75) * size
    while baseline < canvas.height:
        words = rng.choice(VOCABULARY, 28)
        if rng.random() < .2:
            words = words[:int(rng.integers(2, 7))]
        ink = int(rng.integers(10, 100))
        start = (int(rng.integers(0, 35)), baseline)
        draw.text(start, " ".join(words), font=font, fill=ink, anchor="ls")
        baseline += round(advance * rng.choice([1., 1.05, 1.6], p=[.80, .1, .1]))
    return np.asarray(canvas)


def distortion(rng):
    """Return sampling coordinates and tangents to both sets of level curves."""
    strength = float(rng.choice([0, .025, .06, .12, .19], p=[.1, .2, .3, .28, .12]))
    shear = np.clip(rng.normal(0, strength, size=2), -.28, .28)
    field = np.array([ACROSS + shear[0] * DOWN, DOWN + shear[1] * ACROSS], np.float32)
    for kind in ("fold", "curl"):
        angle = rng.uniform(-np.pi, np.pi)
        distance = math.cos(angle) * ACROSS + math.sin(angle) * DOWN - rng.uniform(-36, 36)
        amount = rng.uniform(-strength, strength, size=(2, 1, 1))
        radius = rng.uniform(10, 55)
        curve = np.abs(distance) if kind == "fold" else np.sin(distance / radius) * radius
        field += amount * curve
    horizontal, vertical = field
    horizontal_dy, horizontal_dx = np.gradient(horizontal)
    vertical_dy, vertical_dx = np.gradient(vertical)
    return field, np.stack([-vertical_dx / vertical_dy, -horizontal_dy / horizontal_dx])


def distractors(rng):
    gray = np.full((HEIGHT, WIDTH), 230, dtype=np.float32)
    for _ in range(int(rng.integers(0, 15))):
        endpoints = rng.integers([0, 0], [WIDTH, HEIGHT], size=(2, 2))
        cv.line(gray, *endpoints, int(rng.integers(20, 210)), int(rng.integers(1, 8)), cv.LINE_AA)
    return gray


def camera(rng, gray):
    gray = cv.GaussianBlur(gray, (0, 0), float(rng.uniform(.36, 1.15)))
    if rng.random() < .45:
        factor = rng.uniform(.53, .96)
        low = cv.resize(gray, None, fx=factor, fy=factor, interpolation=cv.INTER_AREA)
        gray = cv.resize(low, (WIDTH, HEIGHT), interpolation=cv.INTER_CUBIC)
    if rng.random() < .48:
        angle = rng.uniform(-np.pi, np.pi)
        distance = math.cos(angle) * ACROSS + math.sin(angle) * DOWN + rng.uniform(-60, 60)
        gray *= 1 - rng.uniform(.03, .46) * np.exp(-abs(distance) / rng.uniform(1, 40))
    gray += rng.normal(0, rng.uniform(0, 6), size=gray.shape)
    gray *= rng.uniform(.65, 1.1)
    local = cv.GaussianBlur(gray, (0, 0), 3.)
    return np.clip((local - gray) / 65., -.65, 2.1)


class PrintPatches(Dataset):
    def __init__(self, seed, bank, count):
        self.seed = seed
        self.count = count
        self.bank = bank

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        field, target = distortion(rng)
        blank = rng.random() < .12
        if blank:
            gray = distractors(rng)
        else:
            page = self.bank[rng.integers(len(self.bank))]
            scale = rng.uniform(1.10, 3.55)
            offset = rng.uniform([220, 200], np.array(page.shape[::-1]) - [220, 200])
            ratios = scale * np.exp(rng.uniform(-.135, .135, size=2))
            points = (np.moveaxis(field, 0, 2) * ratios + offset).astype(np.float32)
            gray = cv.remap(page, points, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
        image = camera(rng, gray.astype(np.float32))
        density = cv.boxFilter(np.maximum(image - .22, 0), -1, (47, 31))
        support = np.clip((density - .016) / .048, 0, 1)
        if blank:
            support.fill(0)
        labels = np.dstack([target[0] * 14, target[1] * 14, support])
        labels = cv.GaussianBlur(labels, (0, 0), 7)[::8, ::8]
        sample = np.moveaxis(labels, 2, 0)
        if rng.random() < .5:
            image = np.roll(image[:, ::-1], 1, axis=1)
            sample = np.roll(sample[:, :, ::-1], 1, axis=2)
            sample[:2] *= -1
        return image[None].copy(), sample.copy()


class TangentField(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (1, 12, 24, 32, 48, 48, 48, 32)
        layers = []
        for index, (incoming, outgoing) in enumerate(zip(channels[:-1], channels[1:], strict=True)):
            layers.extend([nn.Conv2d(incoming, outgoing, 3, stride=2 if index < 3 else 1,
                                     padding=1, bias=False), nn.BatchNorm2d(outgoing), nn.SiLU()])
        self.model = nn.Sequential(*layers, nn.Conv2d(32, 5, 1))

    def forward(self, image):
        return self.model(image)


def loss(prediction, target):
    mask = target[:, 2:3]
    support = functional.binary_cross_entropy_with_logits(prediction[:, 4:5], mask)
    errors = prediction[:, :2] - target[:, :2]
    scale = functional.softplus(prediction[:, 2:4]) + .045
    energy = torch.sqrt(errors.square() + .0025) / scale + torch.log(scale)
    return (energy * mask).sum() / (mask.sum() * 2 + 1) + .55 * support


def reflect(values):
    """Mirror around the first sample so the stride-eight grid stays registered."""
    return torch.cat([values[:, :, :, :1], values[:, :, :, 1:].flip(-1)], dim=-1)


class RowModel(nn.Module):
    def __init__(self, trained):
        super().__init__()
        self.trained = trained

    def forward(self, gray):
        prediction = self.trained(torch.cat([gray, reflect(gray)]))
        direct = prediction[:1]
        flipped = reflect(prediction[1:])
        slope = (direct[:, :1] - flipped[:, :1]) / 28
        disagreement = abs(direct[:, :1] + flipped[:, :1]) * .5
        common = (direct + flipped) * .5
        uncertainty = functional.softplus(common[:, 2:3]) + .045
        confidence = torch.sigmoid(common[:, 4:5])
        quality = confidence**2 * torch.clamp(.22 / (uncertainty + disagreement), 0., 1.)**2
        return torch.cat([slope, quality], dim=1)


def train(fonts, workers):
    rng = np.random.default_rng(74403)
    bank = [texture(rng, index, fonts) for index in range(135)]
    model = TangentField().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .002, total_steps=STEPS, pct_start=.1)
    validation = list(DataLoader(PrintPatches(434910, bank[:20], 256), batch_size=32))
    labels = torch.cat([target for _, target in validation])
    dataset = PrintPatches(24157, bank[20:], STEPS * BATCH)
    training = DataLoader(dataset, batch_size=BATCH, num_workers=workers)
    best = math.inf
    checkpoint = None
    for step, (images, target) in enumerate(training, 1):
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(images.contiguous(memory_format=torch.channels_last)), target)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        schedule.step()
        if step not in (1, 25, 100, STEPS) and step % 250:
            continue
        model.eval()
        with torch.no_grad():
            outputs = torch.cat([model(views) for views, _ in validation])
            score = loss(outputs, labels).item()
            print(f"Step {step}/{STEPS}, validation loss {score:.5f}", flush=True)
            if score < best:
                best = score
                checkpoint = {key: value.clone() for key, value in model.state_dict().items()}
        model.train()
    if checkpoint is None:
        raise ValueError("Training produced no finite checkpoint")
    model.load_state_dict(checkpoint)
    return model.eval()


def export(model, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    dimensions = {"gray": {2: "height", 3: "width"}, "rows": {2: "rows", 3: "columns"}}
    with TemporaryDirectory(dir=output.parent) as temp:
        temporary = Path(temp) / "directions.onnx"
        torch.onnx.export(RowModel(model).eval(), torch.zeros((1, 1, 160, 256)), temporary,
                          input_names=["gray"], output_names=["rows"], opset_version=17,
                          dynamic_axes=dimensions, dynamo=False)
        onnx.checker.check_model(str(temporary))
        temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fonts", nargs=3, metavar=("REGULAR", "ALTERNATE", "ITALIC"),
                        required=True, type=Path)
    parser.add_argument("--render-workers", type=int, default=3)
    args = parser.parse_args()
    torch.manual_seed(249130)
    cv.setNumThreads(1)
    torch.set_num_threads(3)
    model = train(args.fonts, args.render_workers)
    torch.set_num_threads(1)
    export(model, args.output)


if __name__ == "__main__":
    main()
