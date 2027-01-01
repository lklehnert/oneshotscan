"""Estimate actual print baselines on patches with sharp and smooth deformation."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageFont, ImageDraw

import synthetic_documents as documents

HEIGHT, WIDTH = 96, 128
X, Y = np.meshgrid(np.arange(WIDTH, dtype=np.float32) - WIDTH / 2,
                   np.arange(HEIGHT, dtype=np.float32) - HEIGHT / 2)


def texture(rng, fonts, index):
    canvas = Image.new('L', (1000, 880), int(rng.integers(210, 256)))
    draw = ImageDraw.Draw(canvas)
    lines = np.full((canvas.height, canvas.width), 250, np.float32)
    columns = 1 + (index % 4 == 0)
    for col in range(columns):
        size = int(rng.integers(23, 41))
        font = ImageFont.truetype(str(rng.choice(fonts)), size)
        leading = round(size * rng.uniform(1.09, 1.65))
        origin = col * canvas.width // columns
        edge = origin + canvas.width // columns - 14
        baseline = size + 8
        while baseline < canvas.height - 8:
            left = origin + int(rng.integers(6, 32))
            maximum = edge - left
            if rng.random() < .18:
                maximum *= rng.uniform(.25, .75)
            text = ' '.join(rng.choice(documents.WORDS, 25))
            text = text[:max(1, round(len(text) * maximum / draw.textlength(text, font)))]
            while draw.textlength(text, font) > maximum:
                text = text[:-1]
            right = left + round(draw.textlength(text, font))
            draw.text((left, baseline), text, anchor='ls', font=font, fill=int(rng.integers(0, 96)))
            for row in range(max(0, baseline-16), min(canvas.height, baseline+17)):
                lines[row, left:right] = min(abs(row-baseline), 16)
            baseline += leading + int(rng.random() < .10) * leading // 2
    return np.asarray(canvas), np.minimum(lines, 16)


def warp(rng):
    strength = float(rng.choice([0, .018, .055, .11, .185], p=[.12, .21, .29, .26, .12]))
    sx, sy = np.clip(rng.normal(0, strength, 2), -.29, .29)
    u = X + sx * Y
    v = Y + sy * X
    for sharp in [True, False]:
        theta = rng.uniform(-np.pi, np.pi)
        distance = math.cos(theta)*X + math.sin(theta)*Y + rng.uniform(-36, 36)
        radius = rng.uniform(8, 48)
        curve = abs(distance) if sharp else radius * np.sin(distance / radius)
        u += rng.uniform(-strength, strength) * curve
        v += rng.uniform(-strength, strength) * curve
    return u, v


class Samples(Dataset):
    def __init__(self, bank, seed, count):
        self.bank = bank
        self.seed = seed
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        page, distances = self.bank[rng.integers(len(self.bank))]
        u, v = warp(rng)
        scale = rng.uniform(1.45, 3.8)
        u = u * (scale * rng.uniform(.86, 1.14)) + rng.uniform(305, 695)
        v = v * scale + rng.uniform(238, 642)
        gray = cv.remap(page, u, v, cv.INTER_LINEAR, borderValue=240).astype(np.float32)
        # Supervise every fourth column at full vertical resolution. Convert
        # distance from a baseline in the printed page to camera pixels.
        d = cv.remap(distances, u[:, ::4], v[:, ::4], cv.INTER_LINEAR, borderValue=16)
        target = np.exp(-.5 * (d / np.maximum(np.gradient(v[:, ::4], axis=0), 1.) / .94)**2)
        blank = rng.random() < .14
        if blank:
            gray.fill(234)
            target.fill(0)
        if blank or rng.random() < .22:
            for _ in range(int(rng.integers(1, 16 if blank else 4))):
                a, b = rng.integers([0, 0], [WIDTH, HEIGHT], size=(2,2))
                if rng.random() < .4:
                    b[1] = a[1]
                cv.line(gray, a, b, int(rng.integers(10, 210)), int(rng.integers(1, 5)))
        if rng.random() < .48:
            theta = rng.uniform(-np.pi, np.pi)
            distance = math.cos(theta)*X + math.sin(theta)*Y + rng.uniform(-50, 50)
            gray *= 1 - rng.uniform(.04, .52) * np.exp(-abs(distance) / rng.uniform(1, 36))
        gray = cv.GaussianBlur(gray, (0, 0), rng.uniform(.34, 1.12))
        if rng.random() < .36:
            scale = rng.uniform(.56, .96)
            gray = cv.resize(cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA),
                             (WIDTH, HEIGHT), interpolation=cv.INTER_CUBIC)
        gray += rng.normal(0, rng.uniform(.3, 5), size=gray.shape)
        gray *= rng.uniform(.57, 1.1)
        image = np.clip((cv.GaussianBlur(gray, (0, 0), 3.) - gray)/65, -.65, 2.1)
        return image[None], target.reshape(HEIGHT // 4, 4, WIDTH // 4).transpose(1, 0, 2)


def network():
    layers = []
    channels = [1, 12, 24, 28, 32, 32, 32, 24]
    for index, (cin, cout) in enumerate(zip(channels, channels[1:])):
        layers.extend([nn.Conv2d(cin, cout, 3, 2 if index < 2 else 1, 1, bias=False),
                       nn.BatchNorm2d(cout), nn.SiLU()])
    return nn.Sequential(*layers, nn.Conv2d(24, 4, 1))


def loss(pred, target):
    classification = nn.functional.binary_cross_entropy_with_logits(pred, target)
    return classification + (pred.sigmoid() - target).square().mean() * 2


def train(args):
    torch.manual_seed(70772)
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    rng = np.random.default_rng(86410)
    bank = [texture(rng, args.fonts, i) for i in range(120)]
    model = network().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .002, total_steps=args.steps, pct_start=.09)
    best = math.inf
    checkpoint = None
    batch = 16
    validation = list(DataLoader(Samples(bank[:16], 46772, 192), batch_size=32))
    data = Samples(bank[16:], 88616, args.steps * batch)
    training = DataLoader(data, batch_size=batch, num_workers=args.render_workers)
    for step, (images, target) in enumerate(training, 1):
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(images.contiguous(memory_format=torch.channels_last)), target)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        schedule.step()
        if step not in (1, 25, 100, args.steps) and step % 250:
            continue
        model.eval()
        with torch.no_grad():
            score = np.mean([loss(model(x), y).item() for x, y in validation]).item()
        print(f"Step {step}/{args.steps}, validation loss {score:.6f}", flush=True)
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
    dimensions = {"ink": {2: "height", 3: "width"}, "baselines": {2: "down", 3: "across"}}
    with TemporaryDirectory(dir=output.parent) as temp:
        temporary = Path(temp) / "baselines.onnx"
        torch.onnx.export(model, torch.zeros((1, 1, 160, 256)), temporary,
                          input_names=["ink"], output_names=["baselines"], opset_version=17,
                          dynamic_axes=dimensions, dynamo=False)
        onnx.checker.check_model(str(temporary))
        temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--fonts", nargs="+", type=Path, required=True)
    parser.add_argument("--render-workers", type=int, default=2)
    args = parser.parse_args()
    model = train(args)
    torch.set_num_threads(1)
    export(model, args.output)


if __name__ == "__main__":
    main()
